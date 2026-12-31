"""Trains the six networks in networks/ and writes index.html from template.html.

Run:  pip install torch scikit-learn
      python build.py

Each file in networks/ runs from top to bottom, exactly as the page shows it. This
script picks up what it leaves behind (weights, losses, snapshots), puts the numbers
and the commented code into the page, and app.js runs the networks in the browser.
"""

import html
import io
import json
import keyword
import runpy
import tokenize
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).parent
NAMES = ["feedforward", "convolutional", "recurrent", "autoencoder", "gan", "transformer"]
FF_STEPS = [0, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 130, 160, 200, 250, 300, 400]

# The buttons under each diagram: id, name, explanation, and the first and last
# code line (any unique piece of it) that the button marks.
PARTS = {
    "feedforward": [
        ("input", "Input", "Two numbers go in: how far right the dot is (x) and how far up (y).", [("points = ", "points = ")]),
        ("weights", "Weights", "Each line multiplies the number passing through it. Thick lines count more. Blue adds, orange takes away.", [("nn.Linear(2, 5)", "nn.Linear(2, 5)"), ("nn.Linear(5, 4)", "nn.Linear(5, 4)"), ("nn.Linear(4, 1)", "nn.Linear(4, 1)")]),
        ("hidden", "Hidden neurons", "Each neuron adds up what arrives and bends the sum into the range -1 to 1.", [("nn.Tanh(),  # bend each", "nn.Tanh(),  # bend each"), ("nn.Tanh(),  # bend again", "nn.Tanh(),  # bend again")]),
        ("output", "Output", "One number from 0 to 1: the chance that the dot is inside the circle.", [("nn.Sigmoid()", "nn.Sigmoid()")]),
        ("train", "Training", "Guess, measure the mistake, nudge every weight. The slider above replays it.", [("for step in", "optimizer.step()")]),
    ],
    "convolutional": [
        ("input", "Picture", "64 pixels in an 8 by 8 grid. The network sees only their brightness.", [("images = ", "images = ")]),
        ("conv", "Filter", "The same 9 weights visit every spot. A high result means this spot looks like the filter's pattern.", [("nn.Conv2d", "nn.Conv2d")]),
        ("map", "Feature map", "The filter's result at each spot. Negative results become 0, which is what ReLU does.", [("nn.ReLU()", "nn.ReLU()")]),
        ("pool", "Pooling", "Keep only the strongest value in each 2 by 2 block. The map shrinks, and small shifts matter less.", [("nn.MaxPool2d", "nn.MaxPool2d")]),
        ("output", "Scores", "The 8 small maps make 72 clues. A last layer turns them into a chance for each digit.", [("nn.Flatten()", "nn.Linear(72, 10)")]),
    ],
    "recurrent": [
        ("input", "Letters", "The word goes in one letter at a time, in order.", [("for letter in word:", "x = torch.eye")]),
        ("memory", "Memory", "24 numbers that sum up everything read so far. This is also called the hidden state.", [("memory = torch.zeros", "memory = torch.zeros"), ("memory = torch.tanh", "memory = torch.tanh")]),
        ("loop", "The loop", "The arrow to the right: the old memory goes back in with the next letter. The same weights are used every time.", [("self.remember = ", "self.remember = "), ("memory = torch.tanh", "memory = torch.tanh")]),
        ("output", "Prediction", "At each step, the memory alone decides which letter should come next.", [("self.predict = ", "self.predict = "), ("scores.append", "scores.append")]),
    ],
    "autoencoder": [
        ("input", "Original", "A picture goes in as 64 numbers. Nobody tells the network which digit it is.", [("images = ", "images = ")]),
        ("encoder", "Encoder", "Squeezes the 64 numbers down, layer by layer.", [("encoder = nn", "end of the encoder")]),
        ("code", "Code", "The bottleneck: only 2 numbers are left. They are a position on the map.", [("nn.Linear(32, 2)", "nn.Linear(32, 2)")]),
        ("decoder", "Decoder", "Draws a whole picture from those 2 numbers alone.", [("decoder = nn", "end of the decoder")]),
        ("output", "Copy", "Training compares the copy with the original, so the network has to keep what matters most.", [("rebuilt = ", "loss = loss_fn(rebuilt")]),
    ],
    "gan": [
        ("noise", "Noise", "Two random numbers. Different noise gives a different fake.", [("fakes = generator", "fakes = generator")]),
        ("generator", "Generator", "The forger. It never sees a real dot. It learns only from the detective's verdicts.", [("generator = nn", "end of the generator"), ("g_loss = ", "g_opt.step()")]),
        ("real", "Real data", "Dots that lie on a ring. This is what the forger must learn to imitate.", [("def real_dots", "return ring")]),
        ("detective", "Discriminator", "The detective. It sees real and fake dots and says how real each one looks.", [("discriminator = nn", "end of the discriminator"), ("d_loss = loss_fn", "d_opt.step()")]),
        ("feedback", "Feedback", "The dashed arrow: the verdict tells the forger how to move its dots to fool the detective.", [("g_loss = ", "g_opt.step()")]),
    ],
    "transformer": [
        ("embed", "Embeddings", "Each word becomes 16 numbers for its meaning, plus 16 for its place in the sentence.", [("self.word = ", "self.place = "), ("x = self.word", "x = self.word")]),
        ("attend", "Attention", "Every word compares its question (query) with every word's offer (key). A good match makes a thick line.", [("self.query = ", "return self.weights"), ("x = x + self.attend", "x = x + self.attend")]),
        ("think", "Feedforward", "Each word then works through what it collected, in a small feedforward network of its own.", [("self.think = ", "end of the thinking"), ("x = x + self.think", "x = x + self.think")]),
        ("answer", "Answer", "The last word has gathered what it needs, so the answer is read from there.", [("self.answer = ", "self.answer = "), ("return self.answer", "return self.answer")]),
    ],
}


def numbers(x, digits=3):
    """Tensors and lists as rounded plain lists."""
    if hasattr(x, "detach"):
        x = x.detach().tolist()
    return [numbers(v, digits) for v in x] if isinstance(x, list) else round(x, digits)


def train(name):
    """Runs one of the six files and keeps what the page needs."""
    g = runpy.run_path(str(HERE / "networks" / f"{name}.py"))
    if name == "feedforward":
        return {
            "points": numbers(g["points"]), "labels": [int(v) for v in g["inside"]], "steps": FF_STEPS,
            "snapshots": [numbers(g["snapshots"][s]) for s in FF_STEPS], "losses": numbers(g["losses"]),
        }
    if name == "gan":
        return {"snapshots": [numbers(s) for s in g["snapshots"]], "g": numbers(g["g_losses"]), "d": numbers(g["d_losses"])}
    if name == "recurrent":
        return {"weights": {k: numbers(v) for k, v in g["model"].state_dict().items()}, "words": g["words"], "losses": numbers(g["losses"])}
    if name == "transformer":
        return {
            "weights": {k: numbers(v) for k, v in g["model"].state_dict().items()}, "losses": numbers(g["losses"]),
            **{k: g[k] for k in ("vocab", "animals", "objects", "verbs", "feelings", "features")}, "correct": round(g["correct"].item(), 3),
        }
    # The two that use the digits: pixels from 0 to 16 become one letter each, a to q.
    test, digits = g["test"].tolist(), g["digits"]
    pictures = {
        "pictures": ["".join(chr(97 + int(v)) for v in digits.data[i]) for i in test],
        "digits": [int(digits.target[i]) for i in test],
    }
    if name == "convolutional":
        return {"weights": numbers(list(g["model"].parameters())), "losses": numbers(g["losses"]), "accuracy": round(g["accuracy"], 3), **pictures}
    return {"weights": numbers(g["both"]), "losses": numbers(g["losses"], 4), "error": round(g["error"], 4), **pictures}


def show_code(name):
    """The Python file as HTML rows: code on the left, its comment on the right."""
    source = (HERE / "networks" / f"{name}.py").read_text(encoding="utf-8")
    lines = source.splitlines()
    marks = [set() for _ in lines]
    for part, _, _, spans in PARTS[name]:
        for first, last in spans:
            start = next(i for i, line in enumerate(lines) if first in line)
            end = next(i for i, line in enumerate(lines) if i >= start and last in line)
            for i in range(start, end + 1):
                marks[i].add(part)
    pieces = [[] for _ in lines]  # (start column, end column, css class) in each line
    comment = [None] * len(lines)
    for t in tokenize.generate_tokens(io.StringIO(source).readline):
        row = t.start[0] - 1
        if t.type == tokenize.COMMENT:
            comment[row] = t.start[1]
        elif t.type == tokenize.NAME and keyword.iskeyword(t.string):
            pieces[row].append((t.start[1], t.end[1], "k"))
    out = []
    for line, mark, spans, at in zip(lines, marks, pieces, comment):
        code, note = (line, "") if at is None else (line[:at].rstrip(), line[at:])
        indent = len(line) - len(line.lstrip())
        if not line:
            out.append("<div class=gap>\n</div>")
            continue
        if at is not None and not code.strip():
            out.append(f'<div class=head>{line[:indent]}{html.escape(note)}\n</div>')
            continue
        shown, end = "", 0
        for a, b, css in spans:
            shown += html.escape(code[end:a]) + f"<b>{html.escape(code[a:b])}</b>"
            end = b
        shown += html.escape(code[end:])
        gap = "  " if note else ""
        out.append(f'<div data-p="{" ".join(sorted(mark))}"><code>{shown}{gap}</code><i style="--in:{indent}ch">{html.escape(note)}</i>\n</div>')
    return "".join(out)


def show_parts(name):
    return "".join(
        f'<button type=button data-part={key} aria-pressed=false><b>{title}</b><span>{html.escape(text)}</span></button>'
        for key, title, text, _ in PARTS[name]
    )


def main():
    with Pool(3) as pool:
        data = dict(zip(NAMES, pool.map(train, NAMES, chunksize=1)))
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for name in NAMES:
        page = page.replace(f"{{{{code {name}}}}}", show_code(name)).replace(f"{{{{parts {name}}}}}", show_parts(name))
    page = page.replace("{{accuracy}}", f'{data["convolutional"]["accuracy"]:.1%}')
    page = page.replace("{{data}}", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))
    assert "{{" not in page.split('id="data"')[0], "a placeholder in template.html was not filled"
    (HERE / "index.html").write_text(page, encoding="utf-8")
    print(f"Wrote index.html ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
