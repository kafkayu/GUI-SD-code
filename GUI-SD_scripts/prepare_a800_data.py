"""Validate official GUI-SD annotations and bind their screenshots to this host."""
import argparse
import json
import math
import re
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile


def prepare(source, image_root, destination, limit=None):
    from PIL import Image

    if source.resolve() == destination.resolve():
        raise ValueError('The normalized output must be separate from the original annotation file')
    image_root = image_root.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with source.open(encoding='utf-8-sig') as rows:
        temporary = NamedTemporaryFile('w', encoding='utf-8', dir=destination.parent,
                                       suffix='.jsonl', delete=False)
        try:
            with temporary as out:
                for line_number, line in enumerate(rows, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        sample_id = str(row['sample_id'])
                        if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*', sample_id) or sample_id in seen:
                            raise ValueError('Invalid or duplicate sample_id')
                        messages = row['messages']
                        if ([m['role'] for m in messages] != ['system', 'user', 'assistant']
                                or not isinstance(messages[1]['content'], str)
                                or not messages[1]['content'].strip()):
                            raise ValueError('Expected the official three-message screenshot prompt')
                        item = row['images']
                        if isinstance(item, list) and len(item) == 1:
                            item = item[0]
                        if isinstance(item, dict):
                            item = item['path']
                        if not isinstance(item, str):
                            raise ValueError('Expected one screenshot path')
                        parts = PurePosixPath(item.replace('\\', '/')).parts
                        if 'images' not in parts:
                            raise ValueError('Screenshot path must contain the images/ directory')
                        image = image_root.joinpath(*parts[parts.index('images')+1:]).resolve(strict=True)
                        if not image.is_relative_to(image_root) or not image.is_file():
                            raise ValueError('Screenshot is outside the configured image directory')
                        x1, y1, x2, y2 = row['solution']['arguments']['coordinate']
                        if not all(math.isfinite(p) for p in (x1, y1, x2, y2)) or x1 >= x2 or y1 >= y2:
                            raise ValueError('Expected a nonempty pixel bounding box [x1,y1,x2,y2]')
                        meta = row['additional_paras']
                        if isinstance(meta, str):
                            meta = json.loads(meta)
                        with Image.open(image) as screenshot:
                            width, height = screenshot.size
                        if tuple(meta['image_size']) != (width, height):
                            raise ValueError('Annotation and screenshot dimensions differ')
                        if not (x2 > 0 and y2 > 0 and x1 < width and y1 < height):
                            raise ValueError('Bounding box does not overlap screenshot')
                        row['images'] = str(image)
                        seen.add(sample_id)
                        out.write(json.dumps(row, ensure_ascii=False) + '\n')
                    except (ValueError, TypeError, AttributeError, KeyError, OSError) as exc:
                        raise ValueError(f'{source}:{line_number}: {exc}') from exc
                    if limit is not None and len(seen) == limit:
                        break
                if not seen:
                    raise ValueError('Annotation file contains no usable rows')
            Path(temporary.name).replace(destination)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    return len(seen)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    print(f'Prepared {prepare(args.input, args.images, args.output, args.limit)} rows: {args.output}')
