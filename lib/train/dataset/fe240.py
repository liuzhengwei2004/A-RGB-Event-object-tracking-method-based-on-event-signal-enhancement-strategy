import os
import os.path
import torch
import numpy as np
import pandas
import csv
from glob import glob
from collections import OrderedDict
from .base_video_dataset import BaseVideoDataset
from lib.train.data import jpeg4py_loader_w_failsafe
from lib.train.admin import env_settings
from lib.train.dataset.depth_utils import get_x_frame


class FE240(BaseVideoDataset):
    """ VisEvent dataset.
    """

    def __init__(self, root=None, dtype='rgbrgb', split='train', image_loader=jpeg4py_loader_w_failsafe): #  vid_ids=None, split=None, data_fraction=None
        """
        args:

            image_loader (jpeg4py_loader) -  The function to read the images. jpeg4py (https://github.com/ajkxyz/jpeg4py)
                                            is used by default.
            vid_ids - List containing the ids of the videos (1 - 20) used for training. If vid_ids = [1, 3, 5], then the
                    videos with subscripts -1, -3, and -5 from each class will be used for training.
            # split - If split='train', the official train split (protocol-II) is used for training. Note: Only one of
            #         vid_ids or split option can be used at a time.
            # data_fraction - Fraction of dataset to be used. The complete dataset is used by default

            root     - path to the lasot depth dataset.
            dtype    - colormap or depth,, colormap + depth
                        if colormap, it returns the colormap by cv2,
                        if depth, it returns [depth, depth, depth]
        """
        root = env_settings().fe240_dir if root is None else root
        assert split in ['train'], 'Only support train split in VisEvent, got {}'.format(split)
        super().__init__('COESOT', root, image_loader)

        self.dtype = dtype  # colormap or depth
        self.split = split
        self.sequence_list = self._build_sequence_list()


    def _build_sequence_list(self):

        #voxel_path
        # file_path = "data/Disk_C/pengcheng/dataset/COESOT_dataset/train_voxel_list/trainlist.txt"
        file_path = os.path.join(self.root, '{}.txt'.format(self.split))
        sequence_list = pandas.read_csv(file_path, header=None).values.tolist()
        return sequence_list

    def get_name(self):
        return 'coesot'

    def has_class_info(self):
        return False

    def has_occlusion_info(self):
        return True

    def get_num_sequences(self):
        return len(self.sequence_list)

    def _read_bb_anno(self, seq_path):
        bb_anno_file = os.path.join(seq_path, "groundtruth_rect.txt")
        gt = pandas.read_csv(bb_anno_file, delimiter=',', header=None, dtype=np.float32, na_filter=True, low_memory=False).values
        return torch.tensor(gt)

    def _read_target_visible(self, seq_path):
        # Read full occlusion and out_of_view
        occlusion_file = os.path.join(seq_path, "absent.txt")

        with open(occlusion_file, 'r', newline='') as f:
            occlusion = torch.ByteTensor([int(v[0]) for v in list(csv.reader(f))])

        target_visible = occlusion

        return target_visible

    def _get_img_path(self, seq_id):
        return os.path.join(self.root, self.sequence_list[seq_id], self.sequence_list[seq_id] + "_aps")

    def _get_sequence_path(self, seq_id):
        return os.path.join(self.root, self.sequence_list[seq_id][0])

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        bbox = self._read_bb_anno(seq_path)  # xywh just one kind label
        '''
        if the box is too small, it will be ignored
        '''
        # valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid.clone().byte()
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frame_path(self, seq_path, frame_id):
        '''
        return rgb event image path
        '''
        path = seq_path
        #filename = path.split("/")[-1] + '_aps'
        path = os.path.join(path, 'img')

        if os.path.exists(os.path.join(path, '{:04}.png'.format(frame_id))):
            vis_img_files = sorted(glob(os.path.join(path, '*.png')))
        else:
            vis_img_files = sorted(glob(os.path.join(path, '*.jpg')))

        try:
            vis_path = vis_img_files[frame_id]
        except:
            print(f"seq_path: {seq_path}")
            print(f"vis_img_files: {vis_img_files}")
            print(f"frame_id: {frame_id}")

        event_path = vis_path.replace('img', 'inter3_stack')
        # 确保 frame_id 是路径的一部分，否则需要调整逻辑
        event_path = event_path.split(".")[0]
        event_path = event_path + '_3.jpg'
        if not os.path.exists(event_path):
            event_path = event_path.replace('png', 'bmp')

        return vis_path, event_path  # frames start irregularly

    def _get_frame(self, seq_path, frame_id):
        '''
        Return :
            - rgb+event_colormap
        '''

        color_path, event_path = self._get_frame_path(seq_path, frame_id)
        img = get_x_frame(color_path, event_path, dtype=self.dtype, depth_clip=False)

        return img  # (h,w,6)

    def _get_event_frame(self,seq_path, frame_id):
        color_path, event_path = self._get_frame_path(seq_path, frame_id)
        return event_path

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)
        # seq_path = self._get_img_path(seq_id)

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[f_id, ...].clone() for ii, f_id in enumerate(frame_ids)]

        # frame_list = [self._get_frame(seq_path, f_id) for f_id in frame_ids]
        frame_list = [self._get_frame(seq_path, f_id) for ii, f_id in enumerate(frame_ids)]

        object_meta = OrderedDict({'object_class_name': None,
                                   'motion_class': None,
                                   'major_class': None,
                                   'root_class': None,
                                   'motion_adverb': None})

        return frame_list, anno_frames, object_meta