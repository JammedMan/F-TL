from preprocess import ImageFile
from ocr import OCR
from pathlib import Path

def run():
    img = input("Enter file name (including extension):")
    file = Path(f"image/{img}")
    image = ImageFile()
    scan = OCR()
    image.add_image(file)
    result = scan.detect(image, block_size_min=11, block_size_max=30, c_min=2, c_max=6, sizes=2)

    print("Final results:")
    for ids, (box, text, score, tag) in enumerate(result):
        print(f"{ids}. {text} - (conf: {score:.2f}) - {tag}")
    
if __name__ == "__main__":
    run()