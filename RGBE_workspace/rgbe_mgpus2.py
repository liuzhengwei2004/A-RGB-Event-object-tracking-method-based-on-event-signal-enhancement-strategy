import os
from re import search

import cv2
import sys
from os.path import join, isdir, abspath, dirname
import numpy as np
import argparse
import pandas
from lib.train.data.processing_utils import sample_target
#from partd.utils import frame

prj = join(dirname(__file__), '..')
if prj not in sys.path:
    sys.path.append(prj)
import matplotlib
from lib.test.tracker.ostrack import OSTrack
import lib.test.parameter.ostrack as rgbe_params
from lib.train.dataset.depth_utils import get_x_frame
import multiprocessing
import torch
import time
import matplotlib.pyplot as plt
import torch.nn.functional as F
from PIL import Image
import skimage
matplotlib.use('Agg')
from torchvision.utils import make_grid,save_image
import torchvision.transforms as transforms
from torchvision.io import read_image


prv_images = 0

def digit_count(rgb_filename, rgb_path):
    prv_rgb = rgb_filename.lstrip('0')
    number = prv_rgb[5:9]
    prv_num = str(int(number)-1)
    prv_suffix = prv_rgb[9:]
    digit_count = len(prv_num)
    if digit_count == 1:
        prv_str = 'frame000'+ prv_num + prv_suffix
    elif digit_count == 2:
        prv_str = 'frame00' + prv_num + prv_suffix
    elif digit_count == 3:
        prv_str = 'frame0' + prv_num + prv_suffix
    else:
        prv_str = 'frame' + prv_num + prv_suffix
    prv_str = rgb_path.replace(rgb_filename, prv_str)
    prv_event = prv_str.replace('vis_imgs', 'event_imgs')
    return prv_str, prv_event


def get_x_prvframe(rgb_path, image, params):
    parts = rgb_path.split('/')
    rgb_filename = parts[-1]
    global prv_images
    if rgb_filename == 'frame0001.bmp' or rgb_filename == 'frame0001.png':
        np.zeros_like(image)
    else:
        prv_path, prv_event = digit_count(rgb_filename, rgb_path)
        prv_images = get_x_frame(prv_path, prv_event, dtype=getattr(params.cfg.DATA, 'XTYPE', 'rgbrgb'))

    return prv_images

def genConfig(seq_path, set_type):
    if set_type == 'VisEvent':
        RGB_img_list = sorted([seq_path + '/vis_imgs/' + p for p in os.listdir(seq_path + '/vis_imgs') if os.path.splitext(p)[1] == '.bmp'])
        E_img_list = sorted([seq_path + '/event_imgs/' + p for p in os.listdir(seq_path + '/event_imgs') if os.path.splitext(p)[1] == '.bmp'])
        #E_img_list = sorted([seq_path + '/edge_imgs/' + p for p in os.listdir(seq_path + '/edge_imgs') if os.path.splitext(p)[1] == '.tiff'])
        RGB_gt = np.loadtxt(seq_path + '/groundtruth.txt', delimiter=',')
        absent_label = np.loadtxt(seq_path + '/absent_label.txt')
    else:
        if set_type == 'COESOT':
            path = seq_path
            RGB_filename = path.split("/")[-1] + '_aps/'
            Event_filename = path.split("/")[-1] + '_dvs/'

            if os.path.exists(os.path.join(seq_path, RGB_filename,'frame0000.png')):
                RGB_img_list = sorted([seq_path + '/' + RGB_filename + p for p in os.listdir(seq_path + '/' + RGB_filename) if
                                       os.path.splitext(p)[1] == '.png'])
            else:
                RGB_img_list = sorted([seq_path + '/' + RGB_filename + p for p in os.listdir(seq_path + '/' + RGB_filename) if
                                   os.path.splitext(p)[1] == '.bmp'])

            if os.path.exists(os.path.join(seq_path, Event_filename,'frame0000.png')):
                E_img_list = sorted([seq_path + '/' + Event_filename +  p for p in os.listdir(seq_path + '/' + Event_filename) if
                                     os.path.splitext(p)[1] == '.png'])
            else:
                E_img_list = sorted([seq_path + '/' + Event_filename + p for p in os.listdir(seq_path + '/' + Event_filename) if
                                     os.path.splitext(p)[1] == '.bmp'])



            RGB_gt = np.loadtxt(seq_path + '/groundtruth.txt', delimiter=',')
            absent_label = np.loadtxt(seq_path + '/absent.txt')

    return RGB_img_list, E_img_list, RGB_gt, absent_label


def run_sequence(seq_name, seq_home, dataset_name, yaml_name, num_gpu=1, epoch=60, debug=0, script_name='prompt'):
    try:
        worker_name = multiprocessing.current_process().name
        worker_id = int(worker_name[worker_name.find('-') + 1:]) - 1
        gpu_id = worker_id % num_gpu
        #gpu_id = 2

        torch.cuda.set_device(gpu_id)
    except:
        pass

    seq_txt = seq_name
    save_name = '{}'.format(yaml_name)

    #save_path = f'./new_fusion4/lr_and_weight_corner60/results/{dataset_name}/' + save_name + '/' + seq_txt + '.txt'
    #save_folder = f'./new_fusion4/lr_and_weight_corner60/results/{dataset_name}/' + save_name


    save_path = f'./VisEvent/Channel_Concatenation/paper/' + seq_txt + '.txt'
    save_folder = f'./VisEvent/Channel_Concatenation/paper/'

    weight_path = f'./10_weight'  + '.txt'
    weight_folder = f'./10_weight'

    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    if not os.path.exists(weight_folder):
        os.makedirs(weight_folder)

    if os.path.exists(save_path):
        print(f'-1 {seq_name}')
        return

    #save_path = f'.//results/{dataset_name}/' + save_name + '/' + seq_txt + '.txt'
    #save_folder = f'./Attention_map/results/{dataset_name}/' + save_name
    
    rgbs_folder_path = f'./visevent_heatmap/original/heat_rgb/{dataset_name}/'  + seq_txt
    rgbs_folder = f'./visevent_heatmap/original/heat_rgb/{dataset_name}/' + seq_txt

    event_folder_path = f'./visevent_heatmap/original/heat_event/{dataset_name}/' + seq_txt
    event_folder = f'./visevent_heatmap/original/heat_event/{dataset_name}/' + seq_txt

    event_corner_folder_path = f'./visevent_heatmap/original/heat_event_corner/{dataset_name}/' + seq_txt
    event_corner_folder = f'./visevent_heatmap/original/heat_event_corner/{dataset_name}/' + seq_txt

    cross_folder_path = f'./visevent_heatmap/original/heat_cross/{dataset_name}/' +  seq_txt
    cross_folder = f'./visevent_heatmap/original/heat_cross/{dataset_name}/' + seq_txt

    gt_folder_path = f'./visevent_heatmap/original/gt/{dataset_name}/'  + seq_txt
    gt_folder = f'./visevent_heatmap/original/gt/{dataset_name}/'  + seq_txt

    #re_path = f'./re/results/{dataset_name}/' + save_name + '/' + seq_txt + '.png'
    #re_folder = f'./re/results/{dataset_name}/' + save_name

    #er_path = f'./er/results/{dataset_name}/' + save_name + '/' + seq_txt + '.png'
    #er_folder = f'./er/results/{dataset_name}/' + save_name

    search_folder_path = f'./visevent_heatmap/original/search_region/{dataset_name}/'  + seq_txt
    search_folder = f'./visevent_heatmap/original/search_region/{dataset_name}/' + seq_txt


    if not os.path.exists(cross_folder):
        os.makedirs(cross_folder)

    if not os.path.exists(rgbs_folder):
        os.makedirs(rgbs_folder)

    if not os.path.exists(event_folder):
        os.makedirs(event_folder)

    if not os.path.exists(search_folder):
        os.makedirs(search_folder)

    if not os.path.exists(gt_folder):
        os.makedirs(gt_folder)

    if not os.path.exists(event_corner_folder):
        os.makedirs(event_corner_folder)

    #if not os.path.exists(search_folder):
        #os.makedirs(search_folder)

    #if not os.path.exists(re_folder):
        #os.makedirs(re_folder)

    #if not os.path.exists(er_folder):
        #os.makedirs(er_folder)









    if script_name == 'ostrack':
        params = rgbe_params.parameters(yaml_name)
        ostrack = OSTrack(params)  # "VisEvent"
        tracker = OSTrack_RGBE(tracker=ostrack)

    seq_path = seq_home + seq_name
    bb_anno_file = os.path.join(seq_path, "groundtruth.txt")
    gt = pandas.read_csv(bb_anno_file, delimiter=',', header=None, dtype=np.float32, na_filter=True,low_memory=False).values
    print('——————————Process sequence: '+ seq_name +'——————————————')
    RGB_img_list, E_img_list, RGB_gt, absent_label = genConfig(seq_path, dataset_name)
    if absent_label[0] == 0: # first frame is absent in some seqs
        first_present_idx = absent_label.argmax()
        RGB_img_list = RGB_img_list[first_present_idx:]
        E_img_list = E_img_list[first_present_idx:]
        RGB_gt = RGB_gt[first_present_idx:]
    if len(RGB_img_list) == len(RGB_gt):
        result = np.zeros_like(RGB_gt)
        result1 = np.zeros_like(RGB_gt)
        result2 = np.zeros_like(RGB_gt)
    else:
        result = np.zeros((len(RGB_img_list), 4), dtype=RGB_gt.dtype)
        result1 = np.zeros_like(RGB_gt)
        result2 = np.zeros_like(RGB_gt)
    result[0] = np.copy(RGB_gt[0])
    result1[0] = np.copy(RGB_gt[0])
    result2[0] = np.copy(RGB_gt[0])
    toc = 0
    score = 0
    # try:
    for frame_idx, (rgb_path, E_path) in enumerate(zip(RGB_img_list, E_img_list)):
        tic = cv2.getTickCount()#测量某段代码的执行时间
        if frame_idx == 0:
            # initialization
            image = get_x_frame(rgb_path, E_path,dtype=getattr(params.cfg.DATA,'XTYPE','rgbrgb'))
            tracker.initialize(image, RGB_gt[0].tolist())  # xywh
        elif frame_idx > 0:
            # track
            image = get_x_frame(rgb_path, E_path, dtype=getattr(params.cfg.DATA,'XTYPE','rgbrgb'))
            region, confidence, a, b, search_region,re,er,e,result_region,x_weight,z_weight,event_corner= tracker.track(image, E_path)  # xywh
            result[frame_idx] = np.array(region)
            '''
            if frame_idx== 1:
                numpy_array = z_weight.cuda().cpu().numpy()
                # 将NumPy数组写入文本文件
                with open(weight_path, 'a') as file:
                    for row in numpy_array:
                        # 将每一行转换为字符串并写入文件
                        line = ' '.join(map(str, row))
                        new_weight = seq_name + ' : ' + line
                        file.write(line + '\n')
            '''

            idx = f"{frame_idx:0{4}d}"
            
            search_path = search_folder_path + '/' + idx + '.png'
            rgbs_path = rgbs_folder_path + '/' + idx + '.png'
            gt_path = gt_folder_path + '/' + idx + '.png'
            cross_path = cross_folder_path + '/' + idx + '.png'
            event_path = event_folder_path + '/' + idx + '.png'
            event_corner_path = event_corner_folder_path + '/' + idx + '.png'
            '''
            k = F.interpolate(e, scale_factor=16, mode='bilinear')
            k = k.mean(1, keepdim=True)
            k = k[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(k.cpu().numpy(), cmap='jet')
            plt.savefig(event_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            k = F.interpolate(event_corner, scale_factor=16, mode='bilinear')
            k = k.mean(1, keepdim=True)
            k = k[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(k.cpu().numpy(), cmap='jet')
            plt.savefig(event_corner_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()
            

            x = search_region
            x = (x - x.min()) / (x.max() - x.min() + 1e-10)
            # image = x.cuda().cpu().numpy()
            # image = image[0]
            # image = np.transpose(image, (1, 2, 0))
            img = x[:, :, :3]
            plt.axis('off')
            plt.imshow(img)
            plt.savefig(search_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            k = F.interpolate(a, scale_factor=16, mode='bilinear')
            k = k.mean(1, keepdim=True)
            k = k[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(k.cpu().numpy(), cmap='jet')
            plt.savefig(rgbs_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            
            k = F.interpolate(event_corner, scale_factor=16, mode='bilinear')
            k = k.mean(1, keepdim=True)
            k = k[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(k.cpu().numpy(), cmap='jet')
            plt.savefig(event_corner_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()
            



            v = F.interpolate(b, scale_factor=16, mode='bilinear')
            v = v.mean(1, keepdim=True)
            v = v[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(v.cpu().numpy(), cmap='jet')
            plt.savefig(cross_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            last_groundtruth, _, _ = sample_target(image, gt[frame_idx], params.search_factor,
                                                   output_sz=params.search_size)  # (x1, y1, w, h)
            x = last_groundtruth
            x = (x - x.min()) / (x.max() - x.min() + 1e-10)
            # image = x.cuda().cpu().numpy()
            # image = image[0]
            # image = np.transpose(image, (1, 2, 0))
            img = x[:, :, :3]
            plt.axis('off')
            plt.imshow(img)
            plt.savefig(gt_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            
            #calculate IOU
            anno = gt[frame_idx]
            anno = anno.tolist()
            region = torch.tensor(region)
            anno = torch.tensor(anno)
            tl = torch.max(region[:2], anno[:2])
            br = torch.min(region[:2] + region[ 2:] - 1.0, anno[:2] + anno[2:] - 1.0)
            sz = (br - tl + 1.0).clamp(0)
            # Area
            intersection = sz.prod(dim=0)
            union = region[2:].prod(dim=0) + anno[2:].prod(dim=0) - intersection
            iou= intersection / union
            iou = iou.tolist()
            score = score +iou

        
            x = result_region
            x = (x - x.min()) / (x.max() - x.min() + 1e-10)
            #image = x.cuda().cpu().numpy()
            #image = image[0]
            #image = np.transpose(image, (1, 2, 0))
            img=x[:,:,:3]
            plt.axis('off')
            plt.imshow(img)
            plt.savefig(result_region_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()
            
            x = search_region
            x = (x - x.min()) / (x.max() - x.min() + 1e-10)
            #image = x.cuda().cpu().numpy()
            #image = image[0]
            #image = np.transpose(image, (1, 2, 0))
            img=x[:,:,:3]
            plt.axis('off')
            plt.imshow(img)
            plt.savefig(search_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()
            
            k = F.interpolate(a, scale_factor=16, mode='bilinear')
            k = k.mean(1, keepdim=True)
            k = k[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(k.cpu().numpy(), cmap='jet')
            plt.savefig(rgbs_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            eve = F.interpolate(e, scale_factor=16, mode='bilinear')
            eve = eve.mean(1, keepdim=True)
            eve = eve[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(eve.cpu().numpy(), cmap='jet')
            plt.savefig(event_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            v = F.interpolate(b, scale_factor=16, mode='bilinear')
            v = v.mean(1, keepdim=True)
            v = v[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(v.cpu().numpy(), cmap='jet')
            plt.savefig(cross_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            c = F.interpolate(re, scale_factor=16, mode='bilinear')
            c = c.mean(1, keepdim=True)
            c = c[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(c.cpu().numpy(), cmap='jet')
            plt.savefig(re_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()

            d = F.interpolate(er, scale_factor=16, mode='bilinear')
            d = d.mean(1, keepdim=True)
            d = d[0].permute(1, 2, 0)
            plt.axis('off')
            plt.imshow(d.cpu().numpy(), cmap='jet')
            plt.savefig(er_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()
            
            last_groundtruth, _, _ = sample_target(image, gt[frame_idx], params.search_factor,
                                           output_sz=params.search_size)  # (x1, y1, w, h)
            x = last_groundtruth
            x = (x - x.min()) / (x.max() - x.min() + 1e-10)
            # image = x.cuda().cpu().numpy()
            # image = image[0]
            # image = np.transpose(image, (1, 2, 0))
            img = x[:, :, :3]
            plt.axis('off')
            plt.imshow(img)
            plt.savefig(last_groundtruth_path, bbox_inches='tight', pad_inches=0.0)
            plt.show()
            plt.close()
        '''
        toc += cv2.getTickCount() - tic
    toc /= cv2.getTickFrequency()
    '''
    score = score/frame_idx
    score = str(score)
    new_score = seq_name + ' : ' + score +'\n'
    with open(score_path, 'a') as file:
            file.write(new_score)
    '''
    #np.savetxt(save_path, result, fmt='%.14f', delimiter=',')
    print('{} , fps:{}'.format(seq_name, frame_idx / toc))


class OSTrack_RGBE(object):
    def __init__(self, tracker):
        self.tracker = tracker

    def initialize(self, image, region):
        self.H, self.W, _ = image.shape
        gt_bbox_np = np.array(region).astype(np.float32)
        '''Initialize STARK for specific video'''
        init_info = {'init_bbox': list(gt_bbox_np)}  # input must be (x,y,w,h)
        self.tracker.initialize(image, init_info)

    def track(self, img_RGB, event_path):
        '''TRACK'''
        outputs = self.tracker.track(img_RGB, event_path)
        pred_bbox = outputs['target_bbox']
        pred_score = outputs['best_score']
        heat_rgb=outputs['heat_rgb']
        heat_cross=outputs['heat_cross']
        search_region=outputs['search_region']
        re=outputs['re']
        er=outputs['er']
        heat_event=outputs['event']
        result_region=outputs['result_region']
        x_weight = outputs['x_weight']
        z_weight = outputs['z_weight']
        event_corner = outputs['event_corner']
        return pred_bbox, pred_score,heat_rgb,heat_cross,search_region,re,er,heat_event,result_region,x_weight,z_weight,event_corner




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run tracker on RGBE dataset.')
    parser.add_argument('--script_name', type=str, default='ostrack', help='Name of tracking method(ostrack, prompt, ftuning).')
    parser.add_argument('--yaml_name', type=str, default='deep_rgbe', help='Name of tracking method.')
    parser.add_argument('--dataset_name', type=str, default='VisEvent', help='Name of dataset (VisEvent).')
    parser.add_argument('--threads', default=4, type=int, help='Number of threads')
    parser.add_argument('--num_gpus', default=4, type=int, help='Number of gpus')
    parser.add_argument('--epoch', default=60, type=int, help='epochs of ckpt')
    parser.add_argument('--mode', default= 'parallel', type=str, help='running mode: [sequential , parallel]')
    parser.add_argument('--debug', default=1, type=int, help='to vis tracking results')
    parser.add_argument('--video', type=str, default='', help='Sequence name for debug.')
    args = parser.parse_args()

    yaml_name = args.yaml_name
    dataset_name = args.dataset_name
    cur_dir = abspath(dirname(__file__))
    # path initialization
    seq_list = None
    if dataset_name == 'VisEvent':
        seq_home = "/file01/zhengwei/VisEvent_dataset/test_subset/"
        with open(join(seq_home, 'testlist.txt'), 'r') as f:
            seq_list = f.read().splitlines()
        seq_list.sort()
    elif dataset_name == 'COESOT':
        seq_home = "/file01/dataset/VisEvent_dataset/test_subset/"
        with open(join(seq_home, 'test_list.txt'), 'r') as f:
            seq_list = f.read().splitlines()
        seq_list.sort()
    else:
        raise ValueError("Error dataset!")

    start = time.time()
    if args.mode == 'parallel':
        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug, args.script_name) for s in seq_list]
        multiprocessing.set_start_method('spawn', force=True)
        with multiprocessing.Pool(processes=args.threads) as pool:
            pool.starmap(run_sequence, sequence_list)#starmap方法会将sequence_list中的每个元组解包，并将解包后的参数传递给run_sequence函数
    else:
        seq_list = [args.video] if args.video != '' else seq_list
        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug, args.script_name) for s in seq_list]
        for seqlist in sequence_list:
            run_sequence(*seqlist)
    print(f"Totally cost {time.time()-start} seconds!")


