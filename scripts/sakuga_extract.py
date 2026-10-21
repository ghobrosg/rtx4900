"""Safely extract source videos from a (possibly truncated) Sakuga mirror tar shard (RESEARCH_LOG.md section 45).

The tar is untrusted data: members are never extracted by their stored path. Only regular files whose name is exactly './<digits>.<mp4|webm|gif>' are written, to OUT_DIR/<digits>.<ext>,
size-capped, and a truncated last member is skipped.

usage: python -I scripts/sakuga_extract.py SHARD.tar OUT_DIR [--max_videos N]
"""
import argparse
import os
import re
import tarfile

PAT = re.compile(r"^(?:\./)?(\d+)\.(mp4|webm|gif)$")
MAX_BYTES = 400 * 2**20  # no source video should be larger than this


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tar")
    p.add_argument("out")
    p.add_argument("--max_videos", type=int, default=10**9)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n = skipped = 0
    try:
        with tarfile.open(a.tar, "r:") as tf:
            for m in tf:
                if not m.isreg():
                    continue
                g = PAT.match(m.name)
                if g is None or m.size > MAX_BYTES:
                    skipped += 1
                    continue
                dst = os.path.join(a.out, f"{g.group(1)}.{g.group(2)}")
                try:
                    src = tf.extractfile(m)
                    with open(dst + ".part", "wb") as f:
                        left = m.size
                        while left:
                            chunk = src.read(min(left, 1 << 20))
                            if not chunk:
                                raise EOFError("truncated member")
                            f.write(chunk)
                            left -= len(chunk)
                    os.replace(dst + ".part", dst)
                    n += 1
                except EOFError:
                    if os.path.exists(dst + ".part"):
                        os.remove(dst + ".part")
                    print(f"skipped truncated last member {m.name}")
                    break
                if n >= a.max_videos:
                    break
    except (tarfile.ReadError, EOFError) as e:
        print("tar ended early (expected for a partial download):", e)
    print(f"extracted {n} videos to {a.out}; skipped {skipped} non-matching members")


if __name__ == "__main__":
    main()
