"""画面を見て、状況を言葉にする層。ゲーム支援の目にあたる。

なぜ二段構えか
--------------
視覚モデルと対話モデルを分ける。**同じモデルで両方はできない。**

    qwen2.5vl:3b   画面は読めるが **道具を呼べない**(Ollama が 400 を返す)
    qwen3.5:4b     道具を呼べるが **画面が見えない**

汎用のゲーム支援では、ゲーム固有の知識を学習で持てない(どのゲームが
来るか分からない)。だから `web_search` が知識の穴を埋める役になり、
**道具を呼べることは外せない。** よって「視覚モデルが見て言葉にする →
対話モデルが助言する」に分ける。

実測(2026-09-11、合成画面 1280x720):

    画面を読む      1.4 秒
    助言する        6.6 秒(モデルの入れ替えを含む)
    続けて会話      0.2 秒

**入れ替えが挟まるのは画面を見た直後の 1 回だけ。** そのあとの会話は速い。
VRAM 8GB に両方は常駐できない(視覚 3.2GB + 対話 3.4GB)。

見えるものと、見えないもの
--------------------------
**画面には見るべきでないものが映る。** ゲーム以外の窓、通知、個人情報。
既定では**呼ばれたときだけ**撮る。撮った画像は保存しない。
`--save-frames` を明示したときだけ残す(不具合を追うため)。
"""

from __future__ import annotations

import base64
import io
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any, Final

__all__ = [
    "DEFAULT_VISION_MODEL",
    "Frame",
    "Sighting",
    "capture",
    "describe",
    "is_available",
]

#: 画面を読む側。**道具は呼べない**ので、見たものを言葉にするだけを担う。
DEFAULT_VISION_MODEL: Final[str] = "qwen2.5vl:3b"

#: 読み取りに使う生成上限。長くしても助言の材料は増えず、遅くなるだけ。
#: 実測で 160 トークンあれば HUD の数値・敵・持ち物は拾えた。
DESCRIBE_NUM_PREDICT: Final[int] = 160

#: 画面を言葉にするときの指示。**推測させない。**
#: 推測は対話モデル側の仕事で、ここで混ぜると「見えたこと」と
#: 「思ったこと」の区別が消える。
DESCRIBE_PROMPT: Final[str] = (
    # **「説明してください」ではなく「書き写してください」。**
    #
    # 2026-09-12 の実測で、画面の文字が 28px 以上だと訳した:
    # 「Frost Golem」->「凍結ゴーレム」、「Antidote」->「アンチドート」
    # (3 回とも)。24px 以下では訳さない。**大きいほうが訳す。**
    # 読めていないのではなく、読めたから訳している。
    #
    # 画面に日本語が混じるときも訳した(しかも「Frost Golem」->
    # 「氷のゴブリン」と**誤訳**した)。
    #
    # 「訳さないこと」と書いてあっても止まらない。**「説明」を求める
    # 枠組みが訳を招く。** 「書き写す」に変えると、どちらも止まった:
    #
    #     書き方        36px  28px  20px  日本語混じり
    #     説明+訳すな    0/2   0/2   2/2      3/3
    #     英語は英語で   2/2   2/2   2/2      1/3
    #     **書き写す**   2/2   2/2   2/2      3/3
    #
    # 訳されると `web_search` が引けない。1920x1080 のゲームを 1280 に
    # 縮めると 0.67 倍なので、ゲーム内で 42px 以上の HUD 文字が該当する。
    # **実用上よくある大きさ。**
    "ゲーム画面です。**見えている文字をそのまま書き写してください。**"
    "翻訳・要約・言い換えを一切しない。"
    "(例: Sable Cove を「サベイ・コーブ」、Frost Golem を「氷のゴーレム」と"
    "書き換えない)"
    "数値(HP、残量、時刻など)は読み取れたまま書くこと。"
    "短い箇条書きにすること。"
    # **見えている情報だけ**に留めるのは、見たことと思ったことを混ぜない
    # ため。混ぜると、外した助言が「見間違い」か「判断違い」か分けられない。
    "**見えている情報だけを書く。画面に無いことは書かない。"
    "推測や助言は書かないこと。**"
)

#: 送る前に縮める上限(長辺)。大きいほど遅く、読み取りは大して良くならない。
MAX_EDGE: Final[int] = 1280


@dataclass(frozen=True)
class Frame:
    """撮った 1 枚。**既定では保存しない。**"""

    png: bytes
    width: int
    height: int
    captured_at: float
    #: どこを撮ったか。全画面なら None。
    window: str | None = None
    #: 撮れていない(ほぼ一色)か。**専有全画面のゲームは撮れないことがある。**
    blank: bool = False

    def as_base64(self) -> str:
        """Ollama に渡せる形。"""
        return base64.b64encode(self.png).decode()


@dataclass
class Sighting:
    """画面を言葉にした結果。**条件も一緒に持つ。**

    どのモデルで、いつ、どれだけかかったかを残さないと、後から
    「この助言は何を見て出たのか」を追えない。
    """

    text: str
    model: str
    seconds: float
    frame: Frame
    conditions: dict[str, Any] = field(default_factory=dict)
    #: 出力が壊れていたか。**壊れた説明を助言に流さないため。**
    broken: bool = False
    #: そもそも画面が撮れていなかったか(`Frame.blank`)。
    #: **壊れとは分けて持つ。** 直し方が違う(片方はモデル、片方はゲーム設定)。
    blank: bool = False
    #: 出力の上限で説明が途中で切れたか。
    #:
    #: **切れた説明を「画面の全部」として読ませない。** この repo は
    #: 助言の打ち切りを `Advice.truncated` で必ず見せているのに、説明文
    #: だけ守りが無かった(2026-09-13)。実測で、文字の多い画面では
    #: 上限 160 語に対してモデルは 208 語書きたがり、**末尾が黙って
    #: 失われていた。** 説明は上から順(HUD が先、チャットや小地図が後)
    #: なので、失うのは末尾だが、失ったことは分かるようにする。
    truncated: bool = False
    #: 前回の説明に無かった行。**何が変わったかを言うため。**
    #: 見張りが入れる(`gamesession.Watcher`)。呼びかけのときは空。
    new_lines: list[str] = field(default_factory=list)


def is_available(model: str = DEFAULT_VISION_MODEL) -> tuple[bool, str]:
    """視覚モデルと画面取得が使えるか。**使えないなら理由を返す。**

    黙って代替に落ちない。見えていないのに助言すると、利用者には
    区別がつかない。
    """
    try:
        import mss  # noqa: F401
    except ImportError:
        return False, "mss が入っていない(pip install mss)"
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return False, "pillow が入っていない(pip install pillow)"

    from jarvis import client as llm

    try:
        listed = llm.get_client().list()
    except Exception as exc:  # noqa: BLE001 — Ollama 側の事情は色々ある
        return False, f"Ollama の一覧を取れない: {exc}"
    models = getattr(listed, "models", None) or listed.get("models", [])
    names = {getattr(m, "model", None) or m.get("model") for m in models}
    if any(n == model or n == f"{model}:latest" for n in names if n):
        return True, "使える"
    return False, f"{model} が無い(ollama pull {model})"


#: 撮れていないと見なす明暗の幅。
#:
#: **専有全画面(exclusive fullscreen)のゲームは撮れないことがある。**
#: そのとき返るのは真っ黒な画像で、視覚モデルは「黒い画面です」と
#: 正直に答え、助言は「何も見えません」になる。**利用者からは、なぜ
#: 見えないのかが分からない。**
#:
#: 8 は厳しく取ってある。夜の洞窟のような暗い場面でも、HUD や輪郭で
#: これ以上の幅は出る(`eval/game_probe` の 5 場面はいずれも 200 以上)。
BLANK_RANGE: Final[int] = 8


def looks_blank(image: Any) -> bool:
    """撮れていない(ほぼ一色)か。"""
    low, high = image.convert("L").getextrema()
    return (high - low) <= BLANK_RANGE


def _shrink(image: Any, max_edge: int = MAX_EDGE) -> Any:
    """長辺を上限に収める。**大きく送っても読み取りは良くならない。**"""
    from PIL import Image

    if max(image.size) <= max_edge:
        return image
    scale = max_edge / max(image.size)
    size = (int(image.width * scale), int(image.height * scale))
    return image.resize(size, Image.LANCZOS)


def capture(window: str | None = None, max_edge: int = MAX_EDGE,
            active: bool = False) -> Frame:
    """画面を 1 枚撮る。**既定では画面全部。**

    全画面を既定にしているのは、ゲームが複数の窓に分かれることがあり
    (地図、在庫、配信の画面)、前面だけでは状況が欠けるため。
    **そのぶんゲーム以外も映る。** 撮った画像は保存しない。

    **どのゲームかは、撮る範囲とは別に前面の窓の題名から取る。**
    全画面を撮っても、遊んでいるゲームの名前は分かる。

    Args:
        window: 窓の題名の一部。指定するとその窓だけを切り出す。
        max_edge: 長辺の上限。
        active: True なら前面の窓だけを撮る(`window` 指定が優先)。

    Returns:
        撮った 1 枚。題名は `Frame.window` に入る(全画面でも前面の題名)。
    """
    import mss
    from PIL import Image

    box = None
    title = window
    front = active_window()
    if window:
        box = _window_box(window)
    elif active and front:
        title, box = front
    elif front:
        # **撮る範囲は全画面でも、題名は前面から取る。**
        # どのゲームを遊んでいるかは検索の手掛かりとして要る。
        title = front[0]
    # `mss.mss` は 10.x で非推奨。`MSS` が無い古い版でも動くようにしておく。
    grabber = getattr(mss, "MSS", None) or mss.mss
    with grabber() as sct:
        area = box or sct.monitors[0]
        shot = sct.grab(area)
    image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    image = _shrink(image, max_edge)
    blank = looks_blank(image)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Frame(png=buf.getvalue(), width=image.width, height=image.height,
                 captured_at=time.time(), window=title, blank=blank)


def active_window() -> tuple[str, dict[str, int]] | None:
    """いま前面にある窓の題名と矩形。**設定なしでどのゲームにも当たる。**

    窓の題名を人に指定させると、ゲームごとに設定が要る。前面の窓を撮れば
    その手間が消えるうえ、**題名にゲーム名が入っている**ので、
    そのまま検索の手掛かりになる(汎用のゲーム支援では、どのゲームかを
    知らないと `web_search` の問い合わせが作れない)。

    声で話しかけている間、前面にあるのはゲームである。
    """
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None

    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None
    return buf.value, {"left": rect.left, "top": rect.top,
                       "width": width, "height": height}


def _window_box(title_part: str) -> dict[str, int] | None:
    """題名で窓を探して矩形を返す。見つからなければ None(全画面になる)。

    **Windows だけの機能。** 見つからないときに黙って全画面へ落ちるのは
    危ないので、呼び出し側で `window_found` を確かめられるようにしてある。
    """
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None

    user32 = ctypes.windll.user32
    found: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def _each(hwnd: int, _param: int) -> bool:
        length = user32.GetWindowTextLengthW(hwnd)
        if not length:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if title_part.lower() in buf.value.lower() and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(_each, 0)
    if not found:
        return None
    rect = wintypes.RECT()
    user32.GetWindowRect(found[0], ctypes.byref(rect))
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None
    return {"left": rect.left, "top": rect.top, "width": width, "height": height}


#: 画面を読むときの文脈長。**これを渡さないと両方 GPU に載らない。**
#:
#: `describe` だけが `llm.chat` を通らず、options を手で組み立てていた。
#: そのため `num_ctx` が渡らず、モデルの既定 8192 で載っていた。8192 の
#: 視覚(2.9GB→3.1GB)と対話(3.3GB)は 8GB に同時に入らないので、交互に
#: 呼ぶたびに入れ替わっていた。
#:
#: 実測(2026-09-11、毎回ちがう画面を撮って):
#:
#:     置き方                    見る     考える
#:     交互に GPU(8192)         7.5s     5.96s   ← 入れ替えが起きる
#:     視覚を CPU に置く         35.7s    0.70s   ← 画像を食うのが 28s
#:     **両方 GPU(4096)**       2.6s     0.9s    ← 入れ替えが起きない
#:
#: 4096 なら `ollama ps` に 2 つとも 100% GPU で並ぶ。
VISION_NUM_CTX: Final[int] = 4096

#: 画面を読むモデルを CPU に置くか。**既定では置かない。**
#:
#: 一度 CPU を既定にしたが、**測り方が間違っていた。** 同じ画像を
#: 繰り返し読ませていたので、llama.cpp が prompt を覚えてしまい、
#: 画像を食う時間が 0.1 秒に見えていた。ゲームの画面は毎回ちがう。
#: 撮り直して測ると CPU は 35.7〜39.5 秒で、GPU の 2.3〜2.5 秒に対して
#: **15 倍遅い**(画像を食うのに 28 秒かかる)。
#:
#: `VISION_NUM_CTX` を渡せば両方 GPU に載るので、CPU に逃がす理由は
#: 無くなった。**VRAM が足りない機械では `on_cpu=True` が逃げ道になる**
#: (遅いが、対話モデルを追い出さない)。
VISION_ON_CPU: Final[bool] = False


def looks_broken(text: str) -> bool:
    """出力が壊れているか。**同じ字ばかりなら壊れている。**

    2026-09-11 に実機で出た。視覚モデルが `!!!!!!!!!!!!!!!!` だけを
    返すようになり、**降ろすまで直らなかった。** その間は読み取りが
    24/24 から 0/24 に落ちる。引き金は特定できていない
    (箱なし / 英語の箱 / 日本語の箱を 12 枚ずつ流しても再現しなかった)。

    引き金が分からなくても、**壊れたことは分かる。** 壊れた説明が
    そのまま助言に流れると、利用者には見分けがつかない。

    正しい説明が誤判定されないこと: 「HP 10」は字の種類が 5 で通る。
    「なし」は 8 字未満で通る。
    """
    stripped = text.strip()
    if not stripped:
        return True
    return len(set(stripped)) <= 3 and len(stripped) >= 8


def _vision_options(on_cpu: bool) -> dict:
    """画面を読むときの options。**CPU に置くかどうかだけが違う。**"""
    # `temperature` と `num_predict` は `llm.chat` の引数なのでここには入れない。
    options: dict = {
        # **これを忘れると既定の 8192 で載り、対話モデルが GPU に
        # 入らなくなる。** `VISION_NUM_CTX` 参照。
        "num_ctx": VISION_NUM_CTX,
    }
    if on_cpu:
        # `num_gpu: 0` で GPU に層を載せない。VRAM が足りない機械向け。
        options["num_gpu"] = 0
    return options


def describe(frame: Frame, model: str = DEFAULT_VISION_MODEL,
             prompt: str = DESCRIBE_PROMPT,
             on_cpu: bool = VISION_ON_CPU) -> Sighting:
    """撮った 1 枚を言葉にする。**推測はさせない。**

    見えたことと思ったことを分けるため、ここでは事実だけを出させる。
    助言は対話モデル側で、この文章を材料にして作る。
    """
    from jarvis import client as llm

    if frame.blank:
        # **撮れていないならモデルを呼ばない。** 呼んでも「黒い画面です」と
        # 返るだけで 2.9 秒かかり、利用者には理由が分からない。
        return Sighting(
            text="", model=model, seconds=0.0, frame=frame, blank=True,
            conditions={"window": frame.window or "(全画面)",
                        "size": f"{frame.width}x{frame.height}"},
        )

    cut = {"truncated": False}

    def ask() -> str:
        # **`llm.chat` を通すこと。** ここだけ生の client を叩いていたせいで
        # `num_ctx` が落ち、既定の 8192 で載って対話モデルを追い出していた
        # (2026-09-11)。通せば seed / top_k / repeat_penalty も固定される。
        # 画像は message の中なのでそのまま渡る。
        response = llm.chat(
            model,
            [{"role": "user", "content": prompt, "images": [frame.as_base64()]}],
            num_predict=DESCRIBE_NUM_PREDICT,
            # **10 分。** 5 分だと見張りの間隔によっては毎回載せ直しになる。
            keep_alive="10m",
            **_vision_options(on_cpu),
        )
        message = response["message"] if isinstance(response, dict) else response.message
        got = message.get("content") if isinstance(message, dict) else message.content
        if isinstance(response, dict):
            cut["truncated"] = response.get("done_reason") == "length"
        return (got or "").strip()

    started = time.perf_counter()
    text = ask()
    retried = False
    if looks_broken(text):
        # **載っている実体が壊れている。** 降ろさないと直らない(実測、
        # 2026-09-11: 壊れた後は読み取りが 24/24 -> 0/24、降ろせば戻る)。
        retried = True
        try:
            llm.unload(model)
        except Exception:  # noqa: BLE001 — 降ろせなくても、もう一度は試す
            pass
        text = ask()
    elapsed = time.perf_counter() - started
    return Sighting(
        text=text,
        broken=looks_broken(text),
        truncated=bool(cut["truncated"]),
        model=model,
        seconds=round(elapsed, 2),
        frame=frame,
        conditions={
            "num_predict": DESCRIBE_NUM_PREDICT,
            # **どこで走ったかを残す。** 速さの数字が後から比べられない
            "processor": "cpu" if on_cpu else "gpu",
            "max_edge": MAX_EDGE,
            "size": f"{frame.width}x{frame.height}",
            "window": frame.window or "(全画面)",
            # **降ろして引き直したか。** 速さの数字を読むときに要る
            "retried": retried,
        },
    )


def save(frame: Frame, where: pathlib.Path) -> pathlib.Path:
    """撮った 1 枚を残す。**呼ばれたときだけ。**

    既定で保存しないのは、画面にゲーム以外が映るため。
    不具合を追うときに明示的に呼ぶ。
    """
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_bytes(frame.png)
    return where
