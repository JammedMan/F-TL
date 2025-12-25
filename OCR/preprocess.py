import cv2 as cv
from PIL import Image
from pathlib import Path
import numpy as np
import os

class ImageFile:     
    def __init__(self):
        self.image_file = None
        self.image_folder = []
        self.file_extension = ['.png', '.jpg', '.jpeg']
        
        
    def add_image(self, file_or_folder_path):
        folder = Path(file_or_folder_path)
        if folder.exists():
            if folder.is_dir():
                for img in folder.iterdir():
                    if img.suffix.lower() in self.file_extension:
                        self.image_folder.append(str(img))
                return self.image_folder   
            elif folder.is_file() and folder.suffix.lower() in self.file_extension:
                self.image_file = folder
                return self.image_file
        else:
            print('Unsupported File Type')

    def prepare(self, block_size=11, c=3, size=2, method=cv.INTER_NEAREST):
        if self.image_file is not None:
            file = self.image_file
            original = np.array(Image.open(file).convert("RGB"))
            resize = cv.resize(original, None, fx=size, fy=size, interpolation=method)
            recolor = cv.cvtColor(resize, cv.COLOR_RGB2GRAY)
            denoise = cv.fastNlMeansDenoising(recolor, h=3)
            mask = cv.adaptiveThreshold(denoise, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, blockSize=block_size, C=c)
            clahe = cv.createCLAHE(clipLimit=1, tileGridSize=(8,8))
            enhanced = clahe.apply(mask)
            rgb = cv.cvtColor(enhanced, cv.COLOR_GRAY2RGB)
            return rgb
        
        