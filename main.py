"""Detect page regions and optionally transcribe handwriting from one image."""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from cv import device_for
from pipeline import detect, transcribe, transcribe_page_vlm


def read_lines(page, regions, root, reader, device):
    if reader == 'trocr':
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        folder = ROOT / 'models/trocr-uk-silver-human-M'
        model = VisionEncoderDecoderModel.from_pretrained(folder).to(device)
        processor = TrOCRProcessor.from_pretrained(folder)
        return transcribe(page, regions, model, processor, image_root=root,
                          num_beams=4, max_length=130, no_repeat_ngram_size=0)
    if reader == 'qwen':
        from vlm import load_vlm
        adapter = ROOT / 'models/vlm-htr-qwen35-4b/human_polish/best'
        if not adapter.is_dir():
            raise FileNotFoundError(adapter)
        processor, model = load_vlm('qwen35-4b', adapter=adapter, device=device)
        return transcribe_page_vlm(page, regions, image_root=root, batch_size=4,
                                   htr_vlm=(model, processor, 'qwen35-4b'))
    return regions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--reader', choices=['trocr', 'qwen'])
    args = parser.parse_args()
    out = ROOT / 'outputs' / args.image.stem
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    image.save(out / 'page.png')
    page = dict(file_name='page.png', source='demo', image_height=image.height,
                image_width=image.width, regions=[])
    device = device_for()
    detector = ROOT / 'models/rf-hires/rf-small-1536-seed42/best'
    boxes = detect([page], detector, threshold=0.35, device=device, image_root=out)['page.png']
    regions = read_lines(page, boxes, out, args.reader, device)
    draw = ImageDraw.Draw(image)
    for r in regions:
        color = '#00796b' if r['type'] == 'handwritten' else '#d35400'
        draw.rectangle(r['box'], outline=color, width=max(2, image.width // 650))
    image.save(out / 'overlay.png')
    text = ' '.join(r['text'] for r in regions if r.get('text'))
    result = dict(reader=args.reader, regions=regions, text=text)
    (out / 'regions.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(text)
    print(f'{len(regions)} regions saved to {out}')


if __name__ == '__main__':
    main()
