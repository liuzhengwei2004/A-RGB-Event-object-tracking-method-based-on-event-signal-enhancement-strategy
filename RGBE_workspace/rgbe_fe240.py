import os
import cv2
import sys
from os.path import join, isdir, abspath, dirname
import numpy as np
import argparse
prj = join(dirname(__file__), '..')
if prj not in sys.path:
    sys.path.append(prj)

from lib.test.tracker.ostrack import OSTrack
import lib.test.parameter.ostrack as rgbe_params
from lib.train.dataset.depth_utils import get_x_frame
import multiprocessing
import torch
import time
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
    rgb_filename = parts[-1]  # 最后一个部分是文件名
    global prv_images
    if rgb_filename == '0001.jpg' or rgb_filename == '0001.png':
        np.zeros_like(image)
    else:
        prv_path, prv_event = digit_count(rgb_filename, rgb_path)
        prv_images = get_x_frame(prv_path, prv_event, dtype=getattr(params.cfg.DATA, 'XTYPE', 'rgbrgb'))

    return prv_images

def genConfig(seq_path, set_type):
    if set_type == 'VisEvent':
        RGB_img_list = sorted([seq_path + '/vis_imgs/' + p for p in os.listdir(seq_path + '/vis_imgs') if os.path.splitext(p)[1] == '.bmp'])
        E_img_list = sorted([seq_path + '/event_imgs/' + p for p in os.listdir(seq_path + '/event_imgs') if os.path.splitext(p)[1] == '.bmp'])

        RGB_gt = np.loadtxt(seq_path + '/groundtruth.txt', delimiter=',')
        absent_label = np.loadtxt(seq_path + '/absent_label.txt')
    else:
        if set_type == 'FE240':
            path = seq_path
            #RGB_filename = path.split("/")[-1] + '_aps/'
            #Event_filename = path.split("/")[-1] + '_dvs/'

            if os.path.exists(os.path.join(seq_path, 'img/','0000.png')):
                RGB_img_list = sorted([seq_path + '/' + 'img/' + p for p in os.listdir(seq_path + '/' + 'img') if
                                       os.path.splitext(p)[1] == '.png'])
            else:
                RGB_img_list = sorted([seq_path + '/' + 'img/' + p for p in os.listdir(seq_path + '/' + 'img') if
                                   os.path.splitext(p)[1] == '.jpg'])

            if os.path.exists(os.path.join(seq_path, 'inter3_stack/','0000_', '3', '.png')):
                E_img_list = sorted([seq_path + '/' + 'inter3_stack/' +  p for p in os.listdir(seq_path + '/' + 'inter3_stack') if
                                     p.split("_")[-1] == '3.png'])
            else:
                E_img_list = sorted([seq_path + '/' + 'inter3_stack/' + p for p in os.listdir(seq_path + '/' + 'inter3_stack') if
                                     p.split("_")[-1] == '3.jpg'])



            RGB_gt = np.loadtxt(seq_path + '/groundtruth_rect.txt', delimiter=',')
            valid = (RGB_gt[:, 2] > 0) & (RGB_gt[:, 3] > 0)
            absent_label = np.copy(valid).astype(valid.dtype)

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

    if dataset_name == 'VisEvent':
        seq_txt = seq_name + '_001'
    else:
        seq_txt = seq_name
    save_name = '{}'.format(yaml_name)
    save_path = f'./CES/Feature_Fusion/lr_and_weight_edge60/'  + seq_txt + '.txt'
    save_folder = f'./CES/Feature_Fusion/lr_and_weight_edge60/'
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    if os.path.exists(save_path):
        print(f'-1 {seq_name}')
        return

    if script_name == 'ostrack':
        params = rgbe_params.parameters(yaml_name)
        ostrack = OSTrack(params)  # "VisEvent"
        tracker = OSTrack_RGBE(tracker=ostrack)

    seq_path = seq_home + seq_name
    print('——————————Process sequence: '+ seq_name +'——————————————')
    RGB_img_list, E_img_list, RGB_gt, absent_label = genConfig(seq_path, dataset_name)
    result = np.zeros_like(RGB_gt)
    first_present_idx = 0
    if absent_label[0] == 0: # first frame is absent in some seqs
        first_present_idx = absent_label.argmax()
        RGB_img_list = RGB_img_list[first_present_idx:]
        E_img_list = E_img_list[first_present_idx:]
        RGB_gt = RGB_gt[first_present_idx:]

    result[first_present_idx] = np.copy(RGB_gt[0])

    toc = 0
    # try:
    for frame_idx, (rgb_path, E_path) in enumerate(zip(RGB_img_list, E_img_list)):
        tic = cv2.getTickCount()
        if frame_idx == 0:
            # initialization
            image = get_x_frame(rgb_path, E_path, dtype=getattr(params.cfg.DATA,'XTYPE','rgbrgb'))
            tracker.initialize(image, RGB_gt[0].tolist())  # xywh
        elif frame_idx > 0:
            # track
            image = get_x_frame(rgb_path, E_path, dtype=getattr(params.cfg.DATA,'XTYPE','rgbrgb'))
            #prv_image = get_x_prvframe(rgb_path, image, params)
            prv_image = None
            region, confidence = tracker.track(image, prv_image, E_path)  # xywh
            result[frame_idx + first_present_idx] = np.array(region)
        toc += cv2.getTickCount() - tic
    toc /= cv2.getTickFrequency()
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

    def track(self, img_RGB, prv_img, event_path):
        '''TRACK'''
        outputs = self.tracker.track(img_RGB, event_path)
        pred_bbox = outputs['target_bbox']
        pred_score = outputs['best_score']
        return pred_bbox, pred_score


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run tracker on RGBE dataset.')
    parser.add_argument('--script_name', type=str, default='ostrack', help='Name of tracking method(ostrack, prompt, ftuning).')
    parser.add_argument('--yaml_name', type=str, default='fe240', help='Name of tracking method.')
    parser.add_argument('--dataset_name', type=str, default='FE240', help='Name of dataset (VisEvent).')
    parser.add_argument('--threads', default=4, type=int, help='Number of threads')
    parser.add_argument('--num_gpus', default=4, type=int, help='Number of gpus')
    parser.add_argument('--epoch', default=60, type=int, help='epochs of ckpt')
    parser.add_argument('--mode', default='parallel', type=str, help='running mode: [sequential , parallel]')
    parser.add_argument('--debug', default=1, type=int, help='to vis tracking results')
    parser.add_argument('--video', type=str, default='', help='Sequence name for debug.')
    args = parser.parse_args()

    yaml_name = args.yaml_name
    dataset_name = args.dataset_name
    cur_dir = abspath(dirname(__file__))
    # path initialization
    seq_list = None
    if dataset_name == 'VisEvent':
        seq_home = "/data/Disk_D/pengcheng/dataset/VisEvent_dataset/test_subset/"
        with open(join(seq_home, 'testlist.txt'), 'r') as f:
            seq_list = f.read().splitlines()
        seq_list.sort()
    elif dataset_name == 'COESOT':
        seq_home = "/file01/zhengwei/COESOT/test_subset/"
        with open(join(seq_home, 'test_list.txt'), 'r') as f:
            seq_list = f.read().splitlines()
        seq_list.sort()
    elif dataset_name == 'FE240':
        seq_home = "/file02/dataset/FE240/test/"
        with open(join(seq_home, 'test.txt'), 'r') as f:
            seq_list = f.read().splitlines()
        seq_list.sort()
    else:
        raise ValueError("Error dataset!")

    start = time.time()
    if args.mode == 'parallel':
        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug, args.script_name) for s in seq_list]
        multiprocessing.set_start_method('spawn', force=True)
        with multiprocessing.Pool(processes=args.threads) as pool:
            pool.starmap(run_sequence, sequence_list)
    else:
        seq_list = [args.video] if args.video != '' else seq_list
        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug, args.script_name) for s in seq_list]
        for seqlist in sequence_list:
            run_sequence(*seqlist)
    print(f"Totally cost {time.time()-start} seconds!")
