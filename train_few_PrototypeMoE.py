import os
import argparse
import random
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from dataset.medical_few import MedDataset
from CLIP.clip import create_model
from CLIP.tokenizer import tokenize
from CLIP.adapter import CLIP_Inplanted
from PIL import Image
from sklearn.metrics import roc_auc_score, precision_recall_curve, pairwise
from loss import FocalLoss, BinaryDiceLoss
from utils import augment, cos_sim, encode_text_with_prompt_ensemble
from prompt import REAL_NAME
# from models.DynamicPrototype import DynProtoAD
# from models.PrototypeMoE import DynProtoAD
# from models.PrototypeMoEAnatomy import DynProtoAD
from models.pyototypeMoELora import DynProtoAD  # final version


os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings

from logger import get_logger

import pprint

warnings.filterwarnings("ignore")

use_cuda = torch.cuda.is_available()
# device = torch.device("cuda:0" if use_cuda else "cpu")

CLASS_INDEX = {'Brain': 3, 'Liver': 2, 'Retina_RESC': 1, 'Retina_OCT2017': -1, 'Chest': -2, 'Histopathology': -3}


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description='Testing')
    parser.add_argument('--model_name', type=str, default='ViT-L-14-336', help="ViT-B-16-plus-240, ViT-L-14-336")
    parser.add_argument('--pretrain', type=str, default='openai', help="laion400m, openai")
    parser.add_argument('--obj', type=str, default='Retina_RESC')
    parser.add_argument('--data_path', type=str, default='/data/zyzhang/medical_data')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--save_model', type=int, default=1)
    parser.add_argument('--save_path', type=str,default='./ckpt/few-shot/visualization/Retina_RESC')
    # parser.add_argument('--save_path', type=str,default='./ckpt/few-shot/fuxian/Retina_RESC/Prototype_number_ablation')
    # parser.add_argument('--save_path', type=str, default='./ckpt/few-shot/fuxian/Retina_RESC/ProtoScorerMoE_TokenOnly/TextAnchoredGate')
    # MoE_TokenPlusGlobalSlot PrototypeMoE ProtoScorerMoE_TokenOnly ProtoScorerMoE_TokenOnly_Anatomy_aware_learnablePrior  TextAnchoredGate_Residual
    parser.add_argument('--img_size', type=int, default=240)
    parser.add_argument("--epoch", type=int, default=50, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.0001, help="learning rate")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shot', type=int, default=4)
    parser.add_argument('--iterate', type=int,default=0)  # 这里的iterate如果小于0， 那么k-shot 个reference图像将valid里面的正常图像随机挑选K张； 否则从指定的txt文件读取指定的K张（固定的）

    parser.add_argument("--device", type=int, default=0, help="GPU")

    args = parser.parse_args()

    # if args.obj == 'Histopathology':
    #     args.learning_rate=0.001
    # if args.obj == 'Retina_OCT2017':
    #     args.learning_rate=0.001
    #     args.seed=42


    setup_seed(args.seed)

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    logger = get_logger(args.save_path)
    logger.info("config: {}".format(pprint.pformat(args)))

    # fixed feature extractor
    clip_model = create_model(model_name=args.model_name, img_size=args.img_size, device=device,
                              pretrained=args.pretrain, require_pretrained=True)
    clip_model.eval()

    model = CLIP_Inplanted(args, clip_model=clip_model, features=args.features_list).to(device)
    model.eval()

    dynpro = DynProtoAD(args,768,12).to(device)

    for name, param in model.named_parameters():
        param.requires_grad = True

    # optimizer for only adapters
    seg_optimizer = torch.optim.Adam(list(model.seg_adapters.parameters()), lr=args.learning_rate, betas=(0.5, 0.999))
    det_optimizer = torch.optim.Adam(list(model.det_adapters.parameters()), lr=args.learning_rate, betas=(0.5, 0.999))
    dynpro_optimizer = torch.optim.Adam(list(dynpro.parameters()), lr=args.learning_rate, betas=(0.5, 0.999))

    # load test dataset
    kwargs = {'num_workers': 0, 'pin_memory': True} if use_cuda else {}
    test_dataset = MedDataset(args.data_path, args.obj, args.img_size, args.shot,args.iterate)  ## 这里的训练图像来自于args.obj类的test里面的正常和异常图像
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, **kwargs)

    # few-shot image augmentation
    augment_abnorm_img, augment_abnorm_mask = augment(test_dataset.fewshot_abnorm_img, test_dataset.fewshot_abnorm_mask)
    augment_normal_img, augment_normal_mask = augment(test_dataset.fewshot_norm_img)

    augment_fewshot_img = torch.cat([augment_abnorm_img, augment_normal_img], dim=0)
    augment_fewshot_mask = torch.cat([augment_abnorm_mask, augment_normal_mask], dim=0)

    augment_fewshot_label = torch.cat([torch.Tensor([1] * len(augment_abnorm_img)), torch.Tensor([0] * len(augment_normal_img))], dim=0)

    train_dataset = torch.utils.data.TensorDataset(augment_fewshot_img, augment_fewshot_mask, augment_fewshot_label)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)

    # memory bank construction
    support_dataset = torch.utils.data.TensorDataset(augment_normal_img)
    support_loader = torch.utils.data.DataLoader(support_dataset, batch_size=1, shuffle=True, **kwargs)

    # losses
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    loss_bce = torch.nn.BCEWithLogitsLoss()

    # text prompt
    with torch.cuda.amp.autocast(), torch.no_grad():
        text_features = encode_text_with_prompt_ensemble(clip_model, REAL_NAME[args.obj], device)
    text_prompt = text_features.permute(1, 0).unsqueeze(0) # 我自己添加的

    best_result = 0
    best_epoch = 0
    seg_roc_auc_max = 0
    img_roc_auc_max = 0
    img_roc_auc_det_max = 0

    for epoch in range(args.epoch):
        print('epoch ', epoch, ':')

        loss_list = []
        for (image, gt, label) in train_loader:
            image = image.to(device)  # [B,3,240,240]
            with torch.cuda.amp.autocast():
                _, seg_patch_tokens, det_patch_tokens = model(image) # seg_patch_tokens, det_patch_tokens两个都是list:4, 每个元素是[16,290,768]
                seg_patch_tokens = [p[:, 1:, :] for p in seg_patch_tokens] # list:4, 每个元素是[B,289,768]
                det_patch_tokens = [p[:, 1:, :] for p in det_patch_tokens] # list:4, 每个元素是[B,289,768]

                ################# dynpro


                # det loss
                det_loss = 0
                image_label = label.to(device) # [16,]
                for layer in range(len(det_patch_tokens)):
                    det_map_dynpro, det_mapF_dynpro,loss_moe_det = dynpro(det_patch_tokens[layer],text_prompt)  # [B,289,2] [B,240,240, 2]

                    det_patch_tokens[layer] = det_patch_tokens[layer] / det_patch_tokens[layer].norm(dim=-1,keepdim=True)
                    anomaly_map = (100.0 * det_patch_tokens[layer] @ text_features) # [B,289,2]
                    anomaly_map = torch.softmax(anomaly_map, dim=-1)[:, :, 1] # [B,289]

                    anomaly_map = anomaly_map*0.9 + det_map_dynpro[:, :, 1]*0.1 # [B,289]

                    anomaly_score = torch.mean(anomaly_map, dim=-1) # [16,]
                    det_loss += loss_bce(anomaly_score, image_label) + loss_moe_det * 0.1

                if CLASS_INDEX[args.obj] > 0:
                    # pixel level
                    seg_loss = 0
                    mask = gt.squeeze(0).to(device) # [B,1,240,240]
                    mask[mask > 0.5], mask[mask <= 0.5] = 1, 0
                    for layer in range(len(seg_patch_tokens)):
                        seg_map_dynpro, seg_mapF_dynpro,loss_moe_seg = dynpro(seg_patch_tokens[layer], text_prompt)  # [B,289,2] [B, 2,240,240]

                        seg_patch_tokens[layer] = seg_patch_tokens[layer] / seg_patch_tokens[layer].norm(dim=-1,
                                                                                                         keepdim=True)
                        anomaly_map = (100.0 * seg_patch_tokens[layer] @ text_features) # [16,289,2]
                        B, L, C = anomaly_map.shape
                        H = int(np.sqrt(L))
                        anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),size=args.img_size, mode='bilinear', align_corners=True) # [B,2,240,240]
                        anomaly_map = torch.softmax(anomaly_map, dim=1) # [B,2,240,240]
                        # BB, H, W, CC = seg_mapF_dynpro.shape
                        anomaly_map = anomaly_map*0.9 + seg_mapF_dynpro*0.1 # [B,2,240,240]

                        seg_loss += loss_focal(anomaly_map, mask)
                        seg_loss += loss_dice(anomaly_map[:, 1, :, :], mask) + loss_moe_seg * 0.1

                    loss = seg_loss + det_loss + 1e-8
                    loss.requires_grad_(True)
                    seg_optimizer.zero_grad()
                    det_optimizer.zero_grad()
                    dynpro_optimizer.zero_grad()
                    loss.backward()
                    seg_optimizer.step()
                    det_optimizer.step()
                    dynpro_optimizer.step()

                else:
                    loss = det_loss + 1e-8
                    loss.requires_grad_(True)
                    det_optimizer.zero_grad()
                    dynpro_optimizer.zero_grad()
                    loss.backward()
                    det_optimizer.step()
                    seg_optimizer.step()

                loss_list.append(loss.item())

        print("Loss: ", np.mean(loss_list))

        seg_features = [] # 最终是list:44, 每个元素又是一个list:4 每个维度为[290,768]
        det_features = []
        for image in support_loader:
            image = image[0].to(device) # [1,3,240,240]
            with torch.no_grad():
                _, seg_patch_tokens, det_patch_tokens = model(image) # 两个都是list:4, 每个元素是[1,290,768]
                seg_patch_tokens = [p[0].contiguous() for p in seg_patch_tokens] # list:4, 每个元素是[1,290,768]
                det_patch_tokens = [p[0].contiguous() for p in det_patch_tokens] # list:4, 每个元素是[1,290,768]
                seg_features.append(seg_patch_tokens)
                det_features.append(det_patch_tokens)
        seg_mem_features = [torch.cat([seg_features[j][i] for j in range(len(seg_features))], dim=0) for i in
                            range(len(seg_features[0]))]  # list:4, 每个是[12760,768], 12760=290*44
        det_mem_features = [torch.cat([det_features[j][i] for j in range(len(det_features))], dim=0) for i in
                            range(len(det_features[0]))]  # list:4, 每个是[12760,768], 12760=290*44

        if CLASS_INDEX[args.obj] > 0:
            seg_roc_auc, img_roc_auc= test(args, model, test_loader, text_features, seg_mem_features, det_mem_features,dynpro, text_prompt)
            result = (seg_roc_auc + img_roc_auc) / 2
            # print(f'epoch {epoch + 1},{args.obj} AUC {round(img_roc_auc_max, 4)}, pAUC {round(seg_roc_auc_max, 4)}')
            logger.info(
                'epoch {} ,{}, AUC:{}, pAUC:{}'.format(
                    epoch + 1,  args.obj, round(img_roc_auc, 4), round(seg_roc_auc, 4)
                ))
        else:
            img_roc_auc_det = test(args, model, test_loader, text_features, seg_mem_features, det_mem_features,dynpro, text_prompt)
            result = img_roc_auc_det
            # print(f'epoch {epoch + 1},{args.obj}  AUC {round(img_roc_auc_det, 4)}')
            logger.info(
                'epoch {} ,{}, AUC:{}'.format(
                    epoch + 1, args.obj, round(img_roc_auc_det, 4)
                ))


        if result > best_result:
            best_result = result
            best_epoch = epoch

            if CLASS_INDEX[args.obj] > 0:
                seg_roc_auc_max = seg_roc_auc
                img_roc_auc_max = img_roc_auc

            else:
                img_roc_auc_max = img_roc_auc_det
            if args.save_model == 1:
                ckp_path = os.path.join(args.save_path, f'{args.obj}_K12_shot4_0.0001_seed42_iterate0.pth')
                torch.save({'seg_adapters': model.seg_adapters.state_dict(),
                            'det_adapters': model.det_adapters.state_dict(),
                            'dynpro':dynpro.state_dict()},
                           ckp_path)

        if CLASS_INDEX[args.obj] > 0:
            # print(f'Best: epoch {best_epoch + 1},{args.obj} AUC {round(img_roc_auc_max, 4)}, pAUC {round(seg_roc_auc_max, 4)}')
            logger.info(
                'best: epoch {},{}, AUC:{}, pAUC:{}'.format(
                    best_epoch + 1, args.obj, round(img_roc_auc_max, 4), round(seg_roc_auc_max, 4)
                ))
        else:
            # print(f'Best: epoch {best_epoch + 1},{args.obj}  AUC {round(img_roc_auc_det_max, 4)}')
            logger.info(
                'best: epoch {},{}, AUC:{}'.format(
                    best_epoch + 1, args.obj, round(img_roc_auc_max, 4)
                ))

def test(args, model, test_loader, text_features, seg_mem_features, det_mem_features, dynpro, text_prompt):
    gt_list = []
    gt_mask_list = []

    det_image_scores_zero = []
    det_image_scores_few = []

    seg_score_map_zero = []
    seg_score_map_few = []

    normal_map_my_list = [] # 最终list:1805 每个元素是ndarry(1,240,240)
    anomaly_map_my_list = [] # 最终list:1805 每个元素是ndarry(1,240,240)
    anomaly_maps_final_list = [] # 最终ndarry(1085,1,240,240)
    mask_list = [] # 最终list:1805 每个元素是ndarry(240,240)
    path_list = [] # 最终 list:1805 每个元素是图像路径 str '/data/zyzhang/medical_data/Retina_RESC_AD/test/good/img/10_1.png'

    for (image, y, mask,path) in tqdm(test_loader):
        image = image.to(args.device) # [1,3,240,240]
        mask[mask > 0.5], mask[mask <= 0.5] = 1, 0
        path_list.append(path[0])

        with torch.no_grad(), torch.cuda.amp.autocast():
            _, seg_patch_tokens, det_patch_tokens = model(image) # 都是list:4, 每个元素是[1,290,768]
            seg_patch_tokens = [p[0, 1:, :] for p in seg_patch_tokens] # 都是list:4, 每个元素是[289,768]
            det_patch_tokens = [p[0, 1:, :] for p in det_patch_tokens]


            if CLASS_INDEX[args.obj] > 0:

                # few-shot, seg head
                anomaly_maps_few_shot = [] # 最后是list:4 每个元素是[1,240,240]
                for idx, p in enumerate(seg_patch_tokens): # 让seg_mem_features和seg_patch_tokens四个对应的layer层分别计算余弦相似度
                    cos = cos_sim(seg_mem_features[idx], p) # seg_mem_features list:4 每个是[12760,768]；seg_patch_tokens是list:4每个元素是[1,290,768]。 结果cos为 [12760,289]
                    height = int(np.sqrt(cos.shape[1])) # 17
                    anomaly_map_few_shot = torch.min((1 - cos), 0)[0].reshape(1, 1, height, height) # [1,1,17,17]
                    anomaly_map_few_shot = F.interpolate(torch.tensor(anomaly_map_few_shot),
                                                         size=args.img_size, mode='bilinear', align_corners=True) #[1,1,240,240]
                    anomaly_maps_few_shot.append(anomaly_map_few_shot[0].cpu().numpy())
                score_map_few = np.sum(anomaly_maps_few_shot, axis=0) # [1,240,240]
                seg_score_map_few.append(score_map_few)

                # zero-shot, seg head
                anomaly_maps = []
                normal_map_my = []
                anomaly_map_my=[]
                for layer in range(len(seg_patch_tokens)):
                    seg_map_dynpro, seg_mapF_dynpro,_ = dynpro(seg_patch_tokens[layer].unsqueeze(0), text_prompt)  # [1,289,2] [1, 2,240,240,]
                    # B,H,W,_ = seg_mapF_dynpro.shape
                    seg_mapF_dynpro = seg_mapF_dynpro #[B,2,240,240]

                    seg_patch_tokens[layer] /= seg_patch_tokens[layer].norm(dim=-1, keepdim=True)
                    anomaly_map = (100.0 * seg_patch_tokens[layer] @ text_features).unsqueeze(0) # [1,289,2]
                    B, L, C = anomaly_map.shape
                    H = int(np.sqrt(L))
                    anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),size=args.img_size, mode='bilinear', align_corners=True) # [1,2,240,240]
                    anomaly_map = torch.softmax(anomaly_map, dim=1)[:, 1, :, :] # [1,240,240]
                    anomaly_map = anomaly_map*0.9 +seg_mapF_dynpro[:, 1, :, :]*0.1

                    anomaly_maps.append(anomaly_map.cpu().numpy())

                    normal_map_my.append(seg_mapF_dynpro[:, 0, :, :].cpu().numpy()) # 我的方法的分支计算得到的normal图 list 每个元素是ndarry(1,240,240)
                    anomaly_map_my.append(seg_mapF_dynpro[:, 1, :, :].cpu().numpy()) # 我的方法的分支计算得到的anomaly图

                score_map_zero = np.sum(anomaly_maps, axis=0) # [1,240,240]
                seg_score_map_zero.append(score_map_zero)

                normal_map_my = np.sum(normal_map_my, axis=0) # for visualization ndarry (1,240,240)
                normal_map_my_list.append(normal_map_my) # for visualization list 每个元素是ndarry(1,240,240)

                anomaly_map_my = np.sum(anomaly_map_my, axis=0) # for visualization ndarry (1,240,240)
                anomaly_map_my_list.append(anomaly_map_my) # for visualization list 每个元素是ndarry(1,240,240)

                mask_list.append(mask.squeeze().cpu().numpy()) # for visualization list 每个元素是ndarry(240,240)



            else:
                # few-shot, det head
                anomaly_maps_few_shot = []
                for idx, p in enumerate(det_patch_tokens):
                    cos = cos_sim(det_mem_features[idx], p)
                    height = int(np.sqrt(cos.shape[1]))
                    anomaly_map_few_shot = torch.min((1 - cos), 0)[0].reshape(1, 1, height, height)
                    anomaly_map_few_shot = F.interpolate(torch.tensor(anomaly_map_few_shot),size=args.img_size, mode='bilinear', align_corners=True)
                    anomaly_maps_few_shot.append(anomaly_map_few_shot[0].cpu().numpy())
                anomaly_map_few_shot = np.sum(anomaly_maps_few_shot, axis=0)
                score_few_det = anomaly_map_few_shot.mean()
                det_image_scores_few.append(score_few_det)

                # zero-shot, det head
                anomaly_score = 0
                for layer in range(len(det_patch_tokens)):
                    det_map_dynpro, det_mapF_dynpro, _ = dynpro(det_patch_tokens[layer].unsqueeze(0), text_prompt) # [1,289,2] [1,240,240,2]

                    det_patch_tokens[layer] /= det_patch_tokens[layer].norm(dim=-1, keepdim=True)
                    anomaly_map = (100.0 * det_patch_tokens[layer] @ text_features).unsqueeze(0)
                    anomaly_map = torch.softmax(anomaly_map, dim=-1)[:, :, 1]
                    anomaly_map = anomaly_map*0.9 +det_map_dynpro[:,:, 1]*0.1

                    anomaly_score += anomaly_map.mean()
                det_image_scores_zero.append(anomaly_score.cpu().numpy())

            gt_mask_list.append(mask.squeeze().cpu().detach().numpy())
            gt_list.extend(y.cpu().detach().numpy())

    gt_list = np.array(gt_list)
    gt_mask_list = np.asarray(gt_mask_list)
    gt_mask_list = (gt_mask_list > 0).astype(np.int_) # [3715,240,240]

    if CLASS_INDEX[args.obj] > 0:

        seg_score_map_zero = np.array(seg_score_map_zero) # [3715,1,240,240]
        seg_score_map_few = np.array(seg_score_map_few) # [3715,1,240,240]

        seg_score_map_zero = (seg_score_map_zero - seg_score_map_zero.min()) / (
                    seg_score_map_zero.max() - seg_score_map_zero.min())  # [3715,1,240,240]
        seg_score_map_few = (seg_score_map_few - seg_score_map_few.min()) / (
                    seg_score_map_few.max() - seg_score_map_few.min())   # [3715,1,240,240]

        segment_scores = 0.5 * seg_score_map_zero + 0.5 * seg_score_map_few # ndarry (1805,1,240,240)

        anomaly_maps_final_list = segment_scores # for visualization

        # visualizer_MVFA(path_list, normal_map_my_list,anomaly_map_my_list,anomaly_maps_final_list,mask_list,args.img_size, args.save_path, epoch)




        seg_roc_auc = roc_auc_score(gt_mask_list.flatten(), segment_scores.flatten())
        # print(f'{args.obj} pAUC : {round(seg_roc_auc,4)}')

        segment_scores_flatten = segment_scores.reshape(segment_scores.shape[0], -1)
        roc_auc_im = roc_auc_score(gt_list, np.max(segment_scores_flatten, axis=1))
        # print(f'{args.obj} AUC : {round(roc_auc_im, 4)}')

        return seg_roc_auc, roc_auc_im

    else:

        det_image_scores_zero = np.array(det_image_scores_zero)
        det_image_scores_few = np.array(det_image_scores_few)

        det_image_scores_zero = (det_image_scores_zero - det_image_scores_zero.min()) / (
                    det_image_scores_zero.max() - det_image_scores_zero.min())
        det_image_scores_few = (det_image_scores_few - det_image_scores_few.min()) / (
                    det_image_scores_few.max() - det_image_scores_few.min())

        image_scores = 0.5 * det_image_scores_zero + 0.5 * det_image_scores_few
        img_roc_auc_det = roc_auc_score(gt_list, image_scores)
        # print(f'{args.obj} AUC : {round(img_roc_auc_det,4)}')

        return img_roc_auc_det


if __name__ == '__main__':
    main()


