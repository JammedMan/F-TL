from paddleocr import PaddleOCR
from preprocess import ImageFile
import numpy as np
from PIL import Image
import itertools


class OCR:
    def __init__(self):
        self.unwarping = False
        self.orientation = True
        self.orientation_dir = 'model/cls/PP-LCNet_x1_0_doc_ori'
        self.orientation_model = 'PP-LCNet_x1_0_doc_ori'
        self.tl_orientation_dir = 'model/cls/PP-LCNet_x1_0_textline_ori'
        self.tl_orientation_model = 'PP-LCNet_x1_0_textline_ori'
        self.detection_dir = 'model/det/PP-OCRv5_server_det'
        self.detection_model = 'PP-OCRv5_server_det'
        self.recognition_dir = 'model/rec/korean_PP-OCRv5_mobile_rec'
        self.recognition_model = 'korean_PP-OCRv5_mobile_rec'

        self.ocr = PaddleOCR(
            use_doc_unwarping=self.unwarping,
            use_doc_orientation_classify=self.orientation,
            doc_orientation_classify_model_dir=self.orientation_dir,
            textline_orientation_model_dir=self.tl_orientation_dir,
            textline_orientation_model_name=self.tl_orientation_model,
            text_detection_model_dir=self.detection_dir,
            text_detection_model_name=self.detection_model,
            text_recognition_model_dir=self.recognition_dir,
            text_recognition_model_name=self.recognition_model,
        )

    
    def detect(self, image_source:ImageFile, conf_threshold=0.85, block_size_min=11, block_size_max=23, c_min=2, c_max=4, sizes=2):
        def normalized_sum(poly, img_w, img_h):
            # xs = [x / img_w for x, y in poly]
            # x_sum = sum(xs)
            ys = [y / img_h for x, y in poly]
            y_sum = sum(ys)
            return y_sum 

        def sort_by_normalized_sum(lines, img_w, img_h):
            return sorted(lines, key=lambda item: normalized_sum(item[0], img_w, img_h))
        
        predict = []
        if image_source.image_file:
            file = image_source.image_file
            original = np.array(Image.open(file).convert("RGB"))
            orig_h, orig_w = original.shape[0], original.shape[1]
            print("Predicting...")
            predict = self.ocr.predict(original)
            print("Predict finish")
        elif image_source.image_folder:
            return []
        else:
            print("Please add image file/folder first (use .add_image(file_or_folder_path))!")
            return []
        
        result = []
        print("Original Result:")
        for page in predict:
            tag = None
            for box, text, score in zip(page['rec_polys'], page['rec_texts'], page['rec_scores']):
                if score >= conf_threshold:
                    result.append((box, text, score, tag))
                elif score < conf_threshold:
                    result.append((box, text, score, "LOW"))
                else:
                    print("An Error Occured!")
                    
        result = sort_by_normalized_sum(result, orig_w, orig_h)
        for ids, (box, text, score, tag) in enumerate(result):
            ori_coordinate = normalized_sum(box, orig_w, orig_h)
            print(f"{ids}. {text} - (conf: {score:.2f}) - {tag} - {ori_coordinate:.2f}")
        
        block_size_range =  range(block_size_min, block_size_max, 2)
        c_range = range(c_min, c_max)
        while any(tag == "LOW" for _, _, _, tag in result):
            for bs, c in itertools.product(block_size_range, c_range):
                print(f"Processing image with blockSize={bs}, C={c}...")
                variant = image_source.prepare(block_size=bs, c=c, size=sizes)
                print("Predicting image...")
                new_variant = self.ocr.predict(variant)
                var_h, var_w = variant.shape[0], variant.shape[1]
                new_result = []
                for page in new_variant:
                    for new_box, new_text, new_score in zip(page['rec_polys'], page['rec_texts'], page['rec_scores']):
                        if new_score >= conf_threshold:
                            new_result.append((new_box, new_text, new_score, None))
                        else:
                            new_result.append((new_box, new_text, new_score, "LOW"))                  
                new_result = sort_by_normalized_sum(new_result, var_w, var_h)
            
                for idp, (n_box, n_text, n_score, n_tag) in enumerate(new_result):
                    coordinate = normalized_sum(n_box, var_h, var_w)
                    if n_score >= conf_threshold:
                        print(f"{idp}. {n_text} - (conf: {n_score:.2f}) - {n_tag} - {coordinate:.2f}")
                    else:
                        print(f"{idp}. {n_text} - (conf: {n_score:.2f}) - LOW - {coordinate:.2f}")
                
                if len(new_result) == len(result):
                    for idx, (box, text, score, tag) in enumerate(result):
                        new_box, new_text, new_score, new_tag = new_result[idx]
                        if tag == "LOW":
                            if new_score >= conf_threshold:
                                result[idx] = new_result[idx]
                            elif new_score > score:
                                result[idx] = new_result[idx]
                        elif tag is None:
                            if new_score > score:
                                result[idx] = new_result[idx]
                                                                                    
                if all(tag is None for _, _, _, tag in result):
                    print("Completed!")
                    break
                
            if any(tag == "LOW" for _, _, _, tag in result):
                print("Some result are under the threshold")
                break
                
        return result