import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch



def get_Edge(image):
        batch = image.shape[0]
        height, width = image.shape[2:]
        '''

        #特征融合时使用
        edges = np.zeros((batch,3,height,width), dtype=np.uint8)
        mean = torch.tensor([0.485, 0.456, 0.406]).view((1, 3, 1, 1)).cuda()
        std = torch.tensor([0.229, 0.224, 0.225]).view((1, 3, 1, 1)).cuda()
        '''


        # 通道维度级联时使用
        edges = np.zeros((batch,1,height,width), dtype=np.uint8)
        mean = torch.tensor([0.449]).view((1, 1, 1, 1)).cuda()
        std = torch.tensor([0.226]).view((1, 1, 1, 1)).cuda()


        image = image * std + mean
        image = (image * 255).clamp(0, 255).byte()
        for i in range(0,batch):
          img = image[i]
          img = img.permute(1, 2, 0)
          img = img.cpu().numpy()
          '''
          #canny
          res = cv2.Canny(img, 50, 150)
          x = res.shape[0]
          y = res.shape[1]
          
          #laplace
          res = cv2.Laplacian(img, cv2.CV_64F)
          # 转换为8位图像
          res = np.uint8(np.absolute(res))
          x = res.shape[0]
          y = res.shape[1]
          
          res = np.mean(res, axis=-1)  # axis=-1 表示对最后一个维度求平均
          res = res.reshape(x,y,1)
          '''

          gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
          sobel_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0)  # 水平方向梯度
          sobel_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1)  # 垂直方向梯度
          absx = cv2.convertScaleAbs(sobel_x)
          absy = cv2.convertScaleAbs(sobel_y)
          res = cv2.addWeighted(absx, 0.5, absy, 0.5, 0)
          #img = cv2.cvtColor(blank_image, cv2.COLOR_RGB2BGR)
          #cv2.imwrite('/file01/zhengwei/new_Edge.png', res)
          #res = res.reshape(1, x, y)

          edges[i] = res
        edges = torch.from_numpy(edges)
        edges = edges.cuda()
        edges = edges.type(torch.float32)
        return edges