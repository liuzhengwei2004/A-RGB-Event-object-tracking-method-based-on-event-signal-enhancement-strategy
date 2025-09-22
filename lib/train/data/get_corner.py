import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch



def get_Corner(image):
        batch = image.shape[0]
        height, width = image.shape[2:]
        '''
         #特征融合时使用
        corners = np.zeros((batch,3,height,width), dtype=np.uint8)  
        mean = torch.tensor([0.485, 0.456, 0.406]).view((1, 3, 1, 1)).cuda()
        std = torch.tensor([0.229, 0.224, 0.225]).view((1, 3, 1, 1)).cuda()
        '''

        # 通道维度级联时使用
        corners = np.zeros((batch,1,height,width), dtype=np.uint8)
        mean = torch.tensor([0.449]).view((1, 1, 1, 1)).cuda()
        std = torch.tensor([0.226]).view((1, 1, 1, 1)).cuda()


        image = image * std + mean
        image = (image * 255).clamp(0, 255).byte()
        for i in range(0,batch):
          img = image[i]
          img = img.permute(1, 2, 0)
          img = img.cpu().numpy()
          #gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
          height, width = img.shape[:2]
          blank_image = np.zeros((height, width,1), dtype=np.float32)
          blank_image[:] = 255
          num = height * width

          gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
          '''
          dst = cv2.cornerHarris(gray, 2, 3, 0.04)
          dst_norm = np.empty(dst.shape, dtype=np.float32)
          cv2.normalize(dst, dst_norm, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
          dst_norm_scaled = cv2.convertScaleAbs(dst_norm)
          x = dst_norm_scaled.shape[0]
          y = dst_norm_scaled.shape[1]
          dst_norm_scaled = dst_norm_scaled.reshape(x,y,1)
          threshold_value = dst_norm_scaled.mean()
          blank_image[dst_norm_scaled > 145] = 0

          '''
          #sift = cv2.SIFT_create()
          #sift method 
          #kp = sift.detect(img,None)
          
          #KAZE method
          #akaze = cv2.AKAZE_create()
          
          #ORB method
          orb_fast = cv2.ORB_create(nfeatures=num, scoreType=cv2.ORB_FAST_SCORE)
          
          #get corner point
          kp, _ = orb_fast.detectAndCompute(img, None)


          for corner in kp:
            x, y = corner.pt
            x=int(x)
            y=int(y)
            blank_image[y, x, :] = corner.response
          #img = cv2.cvtColor(blank_image, cv2.COLOR_RGB2BGR)
          #cv2.imwrite('/file01/zhengwei/new_corner.png', blank_image)

          blank_image = np.transpose(blank_image, (2, 0, 1))


          corners[i] = blank_image
        corners = torch.from_numpy(corners)
        corners = corners.cuda()
        corners = corners.type(torch.float32)
        return corners


