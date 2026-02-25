import os
import argparse
import random
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from scipy.ndimage import gaussian_filter
from dataset.medical_zero import MedTestDataset, MedTrainDataset
from CLIP.clip import create_model
from CLIP.tokenizer import tokenize
from CLIP.adapter import CLIP_Inplanted
from PIL import Image
from sklearn.metrics import precision_recall_curve
from loss import FocalLoss, BinaryDiceLoss
from utils import augment, encode_text_with_prompt_ensemble
from prompt import REAL_NAME
# from models.prototype import DynProtoAD
# from models.DynamicPrototype import DynProtoAD
# from models.PrototypeMoE import DynProtoAD
from models.pyototypeMoELora import DynProtoAD

import warnings

warnings.filterwarnings("ignore")

from logger import get_logger

import pprint

use_cuda = torch.cuda.is_available()
# device = torch.device("cuda:0" if use_cuda else "cpu")

CLASS_INDEX = {'Brain': 3, 'Liver': 2, 'Retina_RESC': 1, 'Retina_OCT2017': -1, 'Chest': -2,'Histopathology': -3}  # 'Brain', 'Liver', 'Retina_RESC',这三个数据集又像素级标签，可以分割 ，
CLASS_INDEX_INV = {3: 'Brain', 2: 'Liver', 1: 'Retina_RESC', -1: 'Retina_OCT2017', -2: 'Chest', -3: 'Histopathology'}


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
    parser.add_argument('--obj', type=str, default='Brain')
    parser.add_argument('--data_path', type=str, default='/data/zyzhang/medical_data')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--img_size', type=int, default=240)
    parser.add_argument("--epoch", type=int, default=50, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.0001, help="learning rate")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_path', type=str, default='./ckpt/zero-shot/fuxian/Brain/ProtoScorerMoE_TokenOnly/TextAnchoredGate_residual/')
    # ProtoScorerMoE_TokenOnly DynamicPrototype  TextAnchoredGate_residual  TextAnchoredGate_add


    parser.add_argument("--device", type=int, default=3, help="GPU")
    args = parser.parse_args()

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

    dynpro = DynProtoAD(args, 768, 8).to(device)

    for name, param in model.named_parameters():
        param.requires_grad = True

    # optimizer for only adapters
    seg_optimizer = torch.optim.Adam(list(model.seg_adapters.parameters()), lr=args.learning_rate, betas=(0.5, 0.999))
    det_optimizer = torch.optim.Adam(list(model.det_adapters.parameters()), lr=args.learning_rate, betas=(0.5, 0.999))
    dynpro_optimizer = torch.optim.Adam(list(dynpro.parameters()), lr=args.learning_rate, betas=(0.5, 0.999))

    # load dataset and loader
    kwargs = {'num_workers': 0, 'pin_memory': True} if use_cuda else {}
    train_dataset = MedTrainDataset(args.data_path, args.obj, args.img_size,args.batch_size)  # 这里的训练图像选取的是剩余的另外五个数据集的所有的test里面的异常和正常图像之和，并将得到的图像集合打乱顺序
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True, **kwargs)

    test_dataset = MedTestDataset(args.data_path, args.obj, args.img_size)  # 这里的测试图像选取的是args.obj数据集的test里面的异常和正常图像之和
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, **kwargs)

    # losses
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    loss_bce = torch.nn.BCEWithLogitsLoss()

    text_feature_list = [0]
    text_prompt_list = [0]
    # text prompt
    with torch.cuda.amp.autocast(), torch.no_grad():
        for i in [1, 2, 3, -3, -2, -1]:
            text_feature = encode_text_with_prompt_ensemble(clip_model, REAL_NAME[CLASS_INDEX_INV[i]],device)  # [768,2]
            text_feature_list.append(text_feature)  # list7 第一个元素是整数0，后面六个元素是tensor [768,2] todo 不理解为什么第一个元素是0
            text_prompt_list.append(text_feature.permute(1, 0).unsqueeze(0))

    save_score = 0.0
    seg_roc_auc_max = 0.0
    img_roc_auc_det_max = 0.0
    epoch_best = 0
    batch_best = 0

    for epoch in range(args.epoch):
        print('epoch', epoch, ':')

        loss_list = []
        idx = 0
        for (image, image_label, mask, seg_idx) in tqdm(train_loader):


            if idx % (len(train_loader) // 5) == 0:  # 每五
                seg_roc_auc = 0.0
                img_roc_auc_det = 0.0

                if CLASS_INDEX[args.obj] > 0:
                    seg_roc_auc, img_roc_auc_det = test(args, model, test_loader,text_feature_list[CLASS_INDEX[args.obj]], dynpro, text_prompt_list[CLASS_INDEX[args.obj]])
                    score = seg_roc_auc + img_roc_auc_det
                    print(f'epoch {epoch + 1}, batch {idx} ,{args.obj} AUC  {round(img_roc_auc_det, 4)}, pAUC  {round(seg_roc_auc, 4)}')
                    logger.info(
                        'epoch {} batch {},{}, AUC:{}, pAUC:{}'.format(
                            epoch + 1, idx,args.obj, round(img_roc_auc_det, 4), round(seg_roc_auc, 4)
                        ))

                else:
                    img_roc_auc_det = test(args, model, test_loader, text_feature_list[CLASS_INDEX[args.obj]],dynpro, text_prompt_list[CLASS_INDEX[args.obj]])
                    score = img_roc_auc_det
                    print(f'epoch {epoch + 1}, batch {idx},{args.obj} AUC  {round(img_roc_auc_det, 4)}')
                    logger.info(
                        'epoch {} batch {}, {}, AUC:{}'.format(
                            epoch + 1, idx,args.obj, round(img_roc_auc_det, 4)
                        ))

                if score >= save_score:
                    save_score = score
                    epoch_best = epoch
                    batch_best = idx
                    seg_roc_auc_max = seg_roc_auc
                    img_roc_auc_det_max = img_roc_auc_det

                    ckp_path = os.path.join(args.save_path,f'{args.obj}_K8_top8_lr0.0001_seed42_1.0-0.1_7.pth')  # 只保留最好的权重 _K8_topK8_seed111_lr0.0001_3, K8_top7_lr0.0001_seed111_1.0-0.1_img1.5-pix1_5
                    torch.save({'seg_adapters': model.seg_adapters.state_dict(),
                                'det_adapters': model.det_adapters.state_dict(),
                                'dynpro':dynpro.state_dict()},
                               ckp_path)
                if CLASS_INDEX[args.obj] > 0:
                    print(f'best: epoch {epoch_best + 1},batch {batch_best} ,{args.obj} ,AUC  {round(img_roc_auc_det_max, 4)}, pAUC  {round(seg_roc_auc_max, 4)}')
                    logger.info(
                        'best: epoch {} batch {},{}, AUC:{}, pAUC:{}'.format(
                            epoch_best + 1, batch_best,args.obj, round(img_roc_auc_det_max, 4),round(seg_roc_auc_max, 4)
                        ))
                else:
                    print(f'best: epoch {epoch_best + 1}, batch {batch_best},{args.obj}, AUC  {round(img_roc_auc_det_max, 4)}')
                    logger.info(
                        'best: epoch {} batch {},{}, AUC:{}'.format(
                            epoch_best + 1, batch_best,args.obj, round(img_roc_auc_det_max, 4)
                        ))
                print('\n')
            idx += 1

            image = image.squeeze(0).to(device)  # [B,3,240,240]
            seg_idx = seg_idx.item()  #

            with torch.cuda.amp.autocast():
                _, seg_patch_tokens, det_patch_tokens = model(image)  # seg_patch_tokens, det_patch_tokens两个都是list4,每个元素是[B,290,768]
                seg_patch_tokens = [p[:, 1:, :] for p in seg_patch_tokens]  # list4,每个元素是[16,289,768]
                det_patch_tokens = [p[:, 1:, :] for p in det_patch_tokens]  # list4,每个元素是[16,289,768]

                # image level
                det_loss = 0
                image_label = image_label.squeeze(0).to(device)  # tensor (B,)
                for layer in range(len(det_patch_tokens)):
                    det_map_dynpro, det_mapF_dynpro,_ = dynpro(det_patch_tokens[layer],text_prompt_list[seg_idx] )  # [B,289,2] [B,240,240, 2]

                    det_patch_tokens[layer] = det_patch_tokens[layer] / det_patch_tokens[layer].norm(dim=-1, keepdim=True)
                    dd = det_patch_tokens[layer]  # [16,289,768]
                    tt = text_feature_list[seg_idx]  # [768,2]
                    anomaly_map = (100.0 * det_patch_tokens[layer] @ text_feature_list[seg_idx])  # [B,289,2]
                    anomaly_map = torch.softmax(anomaly_map, dim=-1)[:, :, 1]  # [16,289]
                    # anomaly_map = anomaly_map * 0.9 + det_map_dynpro[:, :, 1] * 0.1  # [B,289]
                    # anomaly_map = anomaly_map + det_map_dynpro[:, :, 1] * 0.1 # [B,289]
                    anomaly_map = anomaly_map * 1.0 + det_map_dynpro[:, :, 1] * 0.1



                    anomaly_score = torch.mean(anomaly_map, dim=-1)  # trnsor(B,)
                    det_loss += loss_bce(anomaly_score, image_label)

                if seg_idx > 0:
                    # pixel level
                    seg_loss = 0
                    mask = mask.squeeze(0).to(device)
                    mask[mask > 0.5], mask[mask <= 0.5] = 1, 0
                    for layer in range(len(seg_patch_tokens)):
                        seg_map_dynpro, seg_mapF_dynpro,_ = dynpro(seg_patch_tokens[layer],text_prompt_list[seg_idx])  # [B,289,2] [B, 2,240,240]

                        seg_patch_tokens[layer] = seg_patch_tokens[layer] / seg_patch_tokens[layer].norm(dim=-1,keepdim=True)
                        # print(seg_patch_tokens[layer].shape, text_feature_list[seg_idx].shape) # torch.Size([289, 768]) torch.Size([768, 2])
                        anomaly_map = (100.0 * seg_patch_tokens[layer] @ text_feature_list[seg_idx]) # [B,289,2]
                        B, L, C = anomaly_map.shape
                        H = int(np.sqrt(L))
                        anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),size=args.img_size, mode='bilinear', align_corners=True)
                        anomaly_map = torch.softmax(anomaly_map, dim=1)
                        # BB, H, W, CC = seg_mapF_dynpro.shape
                        # anomaly_map = anomaly_map * 0.9 + seg_mapF_dynpro * 0.1  # [B,2,240,240]
                        # anomaly_map = anomaly_map + seg_mapF_dynpro * 0.01 # [B,2,240,240]
                        anomaly_map = anomaly_map * 1.0 + seg_mapF_dynpro * 0.1



                        seg_loss += loss_focal(anomaly_map, mask)
                        seg_loss += loss_dice(anomaly_map[:, 1, :, :], mask)

                    loss = seg_loss + det_loss  # = focal(seg_out, mask) + bce(det_out, y)  // todo 可能得调一下比例系数
                    loss.requires_grad_(True)
                    seg_optimizer.zero_grad()
                    det_optimizer.zero_grad()
                    dynpro_optimizer.zero_grad()
                    loss.backward()
                    seg_optimizer.step()
                    det_optimizer.step()
                    dynpro_optimizer.step()

                else:
                    loss = det_loss
                    loss.requires_grad_(True)
                    det_optimizer.zero_grad()
                    dynpro_optimizer.zero_grad()
                    loss.backward()
                    det_optimizer.step()
                    dynpro_optimizer.step()

                loss_list.append(loss.item())

        train_dataset.shuffle_dataset()
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True, **kwargs)

        # logs
        print("Loss: ", np.mean(loss_list))


def test(args, seg_model, test_loader, text_features, dynpro, text_prompt):
    gt_list = []
    gt_mask_list = []
    image_scores = []
    segment_scores = []

    for (image, y, mask) in tqdm(test_loader):
        image = image.to(args.device)  # [1,3,240,240]
        mask[mask > 0.5], mask[mask <= 0.5] = 1, 0  # [1,1,240,240]

        with torch.no_grad(), torch.cuda.amp.autocast():
            _, ori_seg_patch_tokens, ori_det_patch_tokens = seg_model(
                image)  # ori_seg_patch_tokens list4 [1,290,768] ori_det_patch_tokens list4 [1,290,768]
            ori_seg_patch_tokens = [p[0, 1:, :] for p in ori_seg_patch_tokens]  # list4 [1,289,768]
            ori_det_patch_tokens = [p[0, 1:, :] for p in ori_det_patch_tokens]  # list4 [1,289,768]

            # image
            anomaly_score = 0
            patch_tokens = ori_det_patch_tokens.copy()  # list4 [1,289,768]
            for layer in range(len(patch_tokens)):
                det_map_dynpro, det_mapF_dynpro,_ = dynpro(patch_tokens[layer].unsqueeze(0),text_prompt)  # [1,289,2] [1,240,240,2]

                patch_tokens[layer] /= patch_tokens[layer].norm(dim=-1, keepdim=True)
                anomaly_map = (100.0 * patch_tokens[layer] @ text_features).unsqueeze(0)  # [1,289,2]
                anomaly_map = torch.softmax(anomaly_map, dim=-1)[:, :, 1]  # [1,289]
                # anomaly_map = anomaly_map * 0.9 + det_map_dynpro[:, :, 1] * 0.1
                # anomaly_map = anomaly_map + det_map_dynpro[:, :, 1] * 0.01
                anomaly_map = anomaly_map * 1.0 + det_map_dynpro[:, :, 1] * 0.1



                anomaly_score += anomaly_map.mean()
            image_scores.append(anomaly_score.cpu())

            # pixel
            patch_tokens = ori_seg_patch_tokens
            anomaly_maps = []
            for layer in range(len(patch_tokens)):
                seg_map_dynpro, seg_mapF_dynpro,_ = dynpro(patch_tokens[layer].unsqueeze(0),text_prompt)  # [1,289,2] [1,2,240,240]
                # B, H, W, _ = seg_mapF_dynpro.shape
                # seg_mapF_dynpro = seg_mapF_dynpro.view(B, 2, H, W)  # [B,2,240,240]

                patch_tokens[layer] /= patch_tokens[layer].norm(dim=-1, keepdim=True)
                anomaly_map = (100.0 * patch_tokens[layer] @ text_features).unsqueeze(0)
                B, L, C = anomaly_map.shape
                H = int(np.sqrt(L))
                anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),size=args.img_size, mode='bilinear', align_corners=True)
                anomaly_map = torch.softmax(anomaly_map, dim=1)[:, 1, :, :]
                # anomaly_map = anomaly_map * 0.9 + seg_mapF_dynpro[:, 1, :, :] * 0.1
                # anomaly_map = anomaly_map*0.9 + seg_mapF_dynpro[:, 1, :, :] * 0.1
                anomaly_map = anomaly_map * 1.0 + seg_mapF_dynpro[:, 1, :, :] * 0.1



                anomaly_maps.append(anomaly_map.cpu().numpy())
            final_score_map = np.sum(anomaly_maps, axis=0)

            gt_mask_list.append(mask.squeeze().cpu().detach().numpy())
            gt_list.extend(y.cpu().detach().numpy())
            segment_scores.append(final_score_map)

    gt_list = np.array(gt_list)
    gt_mask_list = np.asarray(gt_mask_list)
    gt_mask_list = (gt_mask_list > 0).astype(np.int_)

    segment_scores = np.array(segment_scores)
    image_scores = np.array(image_scores)

    segment_scores = (segment_scores - segment_scores.min()) / (segment_scores.max() - segment_scores.min())
    image_scores = (image_scores - image_scores.min()) / (image_scores.max() - image_scores.min())

    img_roc_auc_det = roc_auc_score(gt_list, image_scores)
    # print(f'{args.obj} AUC : {round(img_roc_auc_det,4)}')

    if CLASS_INDEX[args.obj] > 0:
        seg_roc_auc = roc_auc_score(gt_mask_list.flatten(), segment_scores.flatten())
        # print(f'{args.obj} pAUC : {round(seg_roc_auc,4)}')
        return seg_roc_auc, img_roc_auc_det
    else:
        return img_roc_auc_det


if __name__ == '__main__':
    main()


