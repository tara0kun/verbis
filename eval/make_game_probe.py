"""ゲーム画面の設問を組み立てる。**正解が分かっている画面**を描く。

なぜ合成画面か
--------------
実際のゲーム画面を集めるには、そのゲームを持っていて、遊んで、撮る必要がある。
それができるのは利用者だけで、いま手元には 1 枚も無い。

**合成画面の限界をはっきりさせておく。** ここで測れるのは
「読めるはずの文字と数値を読めているか」だけで、**実際のゲームの絵
(質感のある背景、重なる演出、小さい字)で同じ成績が出る保証はない。**
実物が手に入ったら差し替えること。

代わりに、合成でもできる範囲で難しくしてある。

    背景に模様を敷く       単色だと読めて当たり前になる
    文字を小さくする       HUD の実物は小さい
    要素を重ねる           演出が数値にかぶる場面を模す
    紛らわしい数値を置く   「210/300」と「21/30」を同時に出す

何を測るか
----------
**読めたかどうか**だけ。助言の良し悪しは別の物差しで測る
(読み違えたのか判断を誤ったのかを混ぜないため)。
"""

from __future__ import annotations

import json
import pathlib
import random
from typing import Final

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "eval" / "game_probe"
OUT_JSONL = REPO / "eval" / "game_probe.jsonl"

#: 描く大きさ。実測で 1280 に縮めて送るので、その手前の大きさで作る。
SIZE: Final[tuple[int, int]] = (1280, 720)


def _noise_background(draw, rng: random.Random, size: tuple[int, int]) -> None:
    """背景に模様を敷く。**単色だと読めて当たり前になる。**"""
    width, height = size
    for _ in range(90):
        x0 = rng.randint(0, width)
        y0 = rng.randint(0, height)
        radius = rng.randint(20, 140)
        shade = rng.randint(24, 58)
        draw.ellipse([x0, y0, x0 + radius, y0 + radius],
                     fill=(shade, shade + rng.randint(0, 10), shade + rng.randint(0, 16)))


def _font(size: int):
    """小さい字を描くための書体。無ければ既定に落ちる。"""
    from PIL import ImageFont

    for name in ("meiryo.ttc", "YuGothM.ttc", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


ITEMS: Final[list[dict]] = []


def add(scene: str, facts: list[str], draw_fn) -> None:
    """設問を 1 つ足す。

    Args:
        scene: 場面の名前。
        facts: **画面から読めるはずの文字列。** これが正解。
        draw_fn: 画像を描く関数。
    """
    ITEMS.append({"id": f"gp{len(ITEMS) + 1:03d}", "scene": scene,
                  "facts": facts, "draw": draw_fn})


def _hud(draw, rng, size):
    """戦闘中の HUD。**紛らわしい数値を 2 つ置く。**"""
    _noise_background(draw, rng, size)
    small = _font(20)
    tiny = _font(16)
    draw.rectangle([40, 40, 340, 66], fill=(50, 50, 50))
    draw.rectangle([40, 40, 250, 66], fill=(190, 50, 50))
    draw.text((46, 44), "HP 210/300", fill=(255, 255, 255), font=small)
    # 似た形の数値を別の場所に置く(取り違えを検出する)
    draw.text((46, 76), "MP 21/30", fill=(180, 210, 255), font=tiny)
    draw.text((1040, 44), "Lv 47", fill=(255, 230, 150), font=small)
    draw.text((520, 660), "Enemy: Frost Golem", fill=(255, 220, 120), font=small)
    draw.text((46, 660), "Gold 1,284", fill=(230, 230, 230), font=tiny)


def _inventory(draw, rng, size):
    """持ち物の画面。個数を読ませる。"""
    _noise_background(draw, rng, size)
    small = _font(20)
    draw.rectangle([200, 120, 1080, 600], fill=(18, 20, 28), outline=(120, 120, 140))
    draw.text((220, 140), "INVENTORY", fill=(255, 255, 255), font=_font(24))
    rows = [("Healing Potion", "x3"), ("Iron Ore", "x27"),
            ("Ancient Key", "x1"), ("Bread", "x12")]
    for i, (name, count) in enumerate(rows):
        y = 200 + i * 60
        draw.text((240, y), name, fill=(225, 225, 225), font=small)
        draw.text((900, y), count, fill=(255, 230, 150), font=small)


def _dialogue(draw, rng, size):
    """会話の場面。**演出が文字に重なる。**"""
    _noise_background(draw, rng, size)
    draw.rectangle([120, 480, 1160, 660], fill=(12, 14, 22), outline=(150, 150, 170))
    draw.text((150, 500), "Elder Mira", fill=(255, 220, 120), font=_font(22))
    draw.text((150, 545), "The bridge to the north has collapsed.",
              fill=(235, 235, 235), font=_font(20))
    draw.text((150, 580), "Seek the ferryman at Sable Cove.",
              fill=(235, 235, 235), font=_font(20))
    # 文字にかぶる演出
    for i in range(6):
        draw.ellipse([300 + i * 120, 520, 340 + i * 120, 560],
                     outline=(90, 130, 200), width=2)


def _quest(draw, rng, size):
    """進行状況。**分数と時刻を読ませる。**"""
    _noise_background(draw, rng, size)
    small = _font(20)
    draw.rectangle([760, 80, 1240, 340], fill=(16, 18, 26), outline=(120, 120, 140))
    draw.text((780, 100), "QUEST", fill=(255, 255, 255), font=_font(24))
    draw.text((780, 150), "Collect Sunstones  4/7", fill=(230, 230, 230), font=small)
    draw.text((780, 190), "Time left  12:45", fill=(255, 180, 180), font=small)
    draw.text((780, 230), "Reward  850 XP", fill=(180, 255, 180), font=small)


def _map(draw, rng, size):
    """地図。**位置関係を読ませる。**"""
    _noise_background(draw, rng, size)
    small = _font(18)
    draw.rectangle([300, 100, 980, 620], fill=(14, 20, 18), outline=(120, 140, 120))
    draw.text((320, 120), "WORLD MAP", fill=(255, 255, 255), font=_font(22))
    draw.ellipse([600, 340, 624, 364], fill=(90, 220, 90))
    draw.text((632, 344), "You", fill=(200, 255, 200), font=small)
    draw.ellipse([840, 200, 860, 220], fill=(220, 90, 90))
    draw.text((760, 176), "Ruins (NE)", fill=(255, 200, 200), font=small)
    draw.ellipse([400, 500, 420, 520], fill=(90, 140, 220))
    draw.text((360, 530), "Harbor (SW)", fill=(200, 220, 255), font=small)


add("戦闘HUD", ["210/300", "21/30", "47", "Frost Golem", "1,284"], _hud)
add("持ち物", ["Healing Potion", "3", "Iron Ore", "27", "Ancient Key", "12"], _inventory)
add("会話", ["Mira", "bridge", "north", "collapsed", "ferryman", "Sable Cove"], _dialogue)
add("進行状況", ["Sunstones", "4/7", "12:45", "850"], _quest)
add("地図", ["You", "Ruins", "Harbor"], _map)


def main() -> None:
    """画面を描き出し、正解と一緒に記録する。"""
    from PIL import Image, ImageDraw

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in ITEMS:
        rng = random.Random(hash(item["id"]) & 0xFFFF)
        image = Image.new("RGB", SIZE, (22, 24, 32))
        draw = ImageDraw.Draw(image)
        item["draw"](draw, rng, SIZE)
        path = OUT_DIR / f"{item['id']}.png"
        image.save(path)
        rows.append({"id": item["id"], "scene": item["scene"],
                     "facts": item["facts"], "image": path.name})

    OUT_JSONL.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows),
        encoding="utf-8",
    )
    print(f"{OUT_JSONL.name}: {len(rows)} 場面")
    for row in rows:
        print(f"  {row['id']}  {row['scene']:8s} 読めるはず {len(row['facts'])} 項目")
    print()
    print("**合成画面である。** 実際のゲームの絵で同じ成績が出る保証はない。")


if __name__ == "__main__":
    main()
