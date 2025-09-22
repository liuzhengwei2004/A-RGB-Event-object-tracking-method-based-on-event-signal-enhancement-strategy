import math

from lib.models.ostrack import build_ostrack
from lib.test.tracker.basetracker import BaseTracker
import torch
import numpy as np

from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
# for debug
import cv2
import os
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from torch import nn
from torch.autograd import Variable
from math import exp
import torch.nn.functional as F
import torchvision

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])

    return gauss / gauss.sum()


def create_window(window_size, channel,window_type = "gaussion"):
    if window_type=="gaussion":
        _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    if window_type=="average":
        _2D_window = torch.ones(size=(1,1,window_size,window_size))

    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())

    return window

def guide_filter(I,p,window_size,eps=0.1):
    eps = eps**2
    channel = I.shape[1]
    window = create_window(window_size=window_size,channel=I.shape[1],window_type="gaussion")
    if I.is_cuda:
        window = window.cuda(I.get_device())
    pad = nn.ReflectionPad2d(window_size//2)
    mu_i = (F.conv2d(pad(I), window, padding=0, groups=channel))
    mu_p = (F.conv2d(pad(p), window, padding=0, groups=channel))
    mu_ip = (F.conv2d(pad(I*p), window, padding=0, groups=channel))
    cov_ip = mu_ip-mu_i*mu_p
    mu_ii = (F.conv2d(pad(I*I), window, padding=0, groups=channel))
    var_i = mu_ii-mu_i*mu_i
    a = (cov_ip/(var_i+eps))
    b = mu_p-a*mu_i
    mu_a = (F.conv2d(pad(a), window, padding=0, groups=channel))
    mu_b = (F.conv2d(pad(b), window, padding=0, groups=channel))
    GIF_V = mu_a*I+mu_b
    return GIF_V


class OSTrack(BaseTracker):
    def __init__(self, params):
        super(OSTrack, self).__init__(params)
        network = build_ostrack(params.cfg, training=False)
        network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=True)
        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = PreprocessorMM()
        self.state = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE

        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # for debug
        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
            #setattr(params, 'debug', 1)
        self.use_visdom = False  # params.debug
        self.debug = params.debug
        self.frame_id = 0
        self.save_all_boxes = params.save_all_boxes

    def initialize(self, image, info: dict):

        z_patch_arr, resize_factor, z_amask_arr = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)

        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
                                                        template.device).squeeze(1)
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, template_bbox)

        # save states
        self.template_bbox = template_bbox
        self.state = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
        search_region=x_patch_arr
        '''
        x_rgb = search_region[:,:,:3]
        height, width = x_rgb.shape[:2]
        blank_image = np.zeros((height, width, 3), dtype=np.float32)
        blank_image[:] = 255
        num = height * width
        orb_fast = cv2.ORB_create(nfeatures=num, scoreType=cv2.ORB_FAST_SCORE)
        kp, _ = orb_fast.detectAndCompute(x_rgb, None)
        for corner in kp:
            x, y = corner.pt
            x = int(x)
            y = int(y)
            blank_image[y, x, :] = corner.response
        image = cv2.cvtColor(blank_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite('/file01/zhengwei/newcorner.png', image)
        '''




        search = self.preprocessor.process(x_patch_arr)

        '''
        z_rgb = self.z_tensor[:,:3,:,:]
        gt_anno = self.template_bbox * 128
        z_rgb = z_rgb[0]
        gt= gt_anno[0]
        gt= gt.cuda().cpu().numpy()
        x,y,w,h = gt
        import torch
        from PIL import Image, ImageDraw
        import numpy as np

        # 假设你有一个 PyTorch 张量
        z_rgb = z_rgb * 255  # 随机生成一个 3 通道图像
        z_rgb = z_rgb.permute(1, 2, 0)  # 转换为 (H, W, C) 格式的 numpy 数组
        z_rgb = z_rgb.cuda().cpu().numpy()
        image = cv2.cvtColor(z_rgb, cv2.COLOR_RGB2BGR)
        # 将 numpy 数组转换为 PIL 图像
        cv2.rectangle(image, (int(x), int(y)), (int(x) + int(w), int(y) + int(h)), (0, 0, 255), 2)  # BGR 红色

        # 显示图像（可选）
        cv2.imwrite('/file01/zhengwei/template.png', image)
        '''




        with torch.no_grad():
            x_tensor = search
            out_dict,a,b,c,d,e,x_weight,z_weight,event_corner= self.network.forward(
                template=self.z_tensor, template_anno = self.template_bbox,search=x_tensor, ce_template_mask=self.box_mask_z)

        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes,best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()
        pred_boxes = pred_boxes.view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        result_region,_,_=sample_target(image, self.state, self.params.search_factor,output_sz=self.params.search_size)
        # for debug
        self.debug = 0
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 255), 2)
            cv2.imshow('debug_vis1', image_BGR)
            image_EVENT = cv2.cvtColor(image[:,:,3:], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_EVENT, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_EVENT, 'weight:' + str(x_weight.cuda().cpu().numpy()[0]), (40, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 0), 2)
            cv2.imshow('debug_vis2', image_EVENT)
            cv2.waitKey(1)

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score,
                    "heat_rgb": a,
                    "heat_cross": b,
                    "re": c,
                    "er": d,
                    "event":e,
                    "search_region": search_region,
                    "result_region": result_region,
                    "x_weight": x_weight,
                    "z_weight":z_weight,
                    "event_corner":event_corner}
        else:
            return {"target_bbox": self.state,
                    "best_score": max_score,
                    "heat_rgb": a,
                    "heat_cross": b,
                    "re": c,
                    "er": d,
                    "event": e,
                    "search_region": search_region,
                    "result_region": result_region,
                    "x_weight": x_weight,
                    "z_weight":z_weight,
                    "event_corner":event_corner}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

def get_tracker_class():
    return OSTrack
