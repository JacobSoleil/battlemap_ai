"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Natural-language front end: free text -> SceneSpec.

Pipeline: normalise -> stem plurals -> negation scoping -> TF-IDF (word 1-2 grams + char 3-5 grams)
-> multinomial logistic regression (setting) + one-vs-rest logistic regression (8 feature flags).
"""
from __future__ import annotations
import re
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from .spec import SceneSpec, SETTINGS, FLAGS

STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "is", "are", "it", "its", "this", "that",
        "some", "any", "my", "our", "and", "or", "i", "need", "want", "please", "create", "make", "generate",
        "draw", "map", "battlemap", "battle", "encounter", "scene"}
NEGATORS = {"no", "without", "not", "never", "nor", "lacking", "minus"}
STOPPERS = {"but", "and", "with", "plus", "also", "featuring", "including", "has", "have", "containing", ".", ",", ";", "!", "?"}
SKIP_IN_SCOPE = {"a", "an", "the", "any", "or", "of"}
NEG_SCOPE = 4


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("sses"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def preprocess(text: str) -> str:
    """Lower-case, strip, stem plurals, mark tokens inside a negation scope as NOT_<tok>."""
    text = text.lower().replace("-", " ").replace("/", " ")
    toks = re.findall(r"[a-z0-9']+|[,.;!?]", text)
    out, neg_left = [], 0
    for tok in toks:
        if tok in NEGATORS:
            neg_left = NEG_SCOPE
            continue
        if tok in STOPPERS:
            neg_left = 0
            if tok in {",", ".", ";", "!", "?"}:
                continue
        if tok in SKIP_IN_SCOPE and neg_left:
            continue
        s = _stem(tok)
        if s in STOP:
            continue
        if neg_left:
            out.append("NOT_" + s)
            neg_left -= 1
        else:
            out.append(s)
    return " ".join(out)


# ----------------------------------------------------------------------------- synthetic training prompts
SETTING_TERMS = {
    "plains":  ["plains", "grassland", "meadow", "prairie", "grassy field", "rolling hills", "pasture", "steppe"],
    "forest":  ["forest", "woods", "woodland", "grove", "jungle", "pine forest", "wooded glade", "forest clearing"],
    "swamp":   ["swamp", "bog", "marsh", "fen", "wetlands", "mire", "bayou", "murky swamp"],
    "desert":  ["desert", "dunes", "sand dunes", "oasis", "arid badlands", "sandy wastes", "scorching desert"],
    "tundra":  ["tundra", "snowfield", "frozen wasteland", "glacier", "icy plains", "snowy hills", "arctic ice field", "winter landscape"],
    "volcano": ["volcano", "volcanic crater", "lava field", "caldera", "lava flows", "ashen volcanic slopes", "obsidian wastes", "volcanic island"],
    "cave":    ["cave", "cavern", "grotto", "underground cavern", "mine tunnels", "natural caves", "cave system", "cave network"],
    "dungeon": ["dungeon", "crypt", "catacombs", "castle dungeon", "prison cells", "vault", "tomb", "underground temple"],
    "tavern":  ["tavern", "inn", "pub", "alehouse", "saloon", "common room", "taproom", "roadside inn"],
    "village": ["village", "hamlet", "town square", "market town", "settlement", "farming village", "small town", "trading post"],
    "ruins":   ["ruins", "ruined temple", "crumbling fort", "abandoned castle", "collapsed tower", "ancient ruins", "overgrown ruins", "broken keep"],
}
FEATURE_TERMS = {
    "river":    ["river", "stream", "creek", "brook", "rushing river", "winding river", "rapids"],
    "lake":     ["lake", "pond", "lagoon", "small lake", "tarn", "still pond"],
    "road":     ["road", "dirt road", "path", "trail", "cobblestone road", "highway", "track", "lane", "winding path"],
    "bridge":   ["bridge", "stone bridge", "wooden bridge", "rope bridge", "footbridge", "drawbridge"],
    "building": ["house", "cabin", "hut", "cottage", "barn", "shack", "farmhouse", "watchtower", "small building", "chapel", "lodge"],
    "clutter":  ["crates", "barrels", "debris", "rubble", "scattered supplies", "clutter", "boxes", "junk", "wreckage"],
}
MODIFIER_TERMS = {
    "dense":  ["dense", "thick", "overgrown", "crowded", "tangled", "packed"],
    "sparse": ["sparse", "barren", "wide open", "bare", "empty", "desolate"],
}
INTROS = ["", "", "a ", "an ", "the ", "battlemap of a ", "map of a ", "create a ", "generate a ", "I need a ",
          "draw a ", "ambush in a ", "boss fight in a ", "encounter in a ", "a tabletop map of a ", "a top down view of a "]
LINKS = ["with", "featuring", "that has", "including", "and", "containing", "plus", "with a"]
TRAILERS = ["", "", "", " for 4 players", " at night", " in the rain", " for a level 5 party", " misty and quiet",
            " for a goblin ambush", " with fog", " for a dragon fight", " lit by torches", " at dawn", " for my campaign"]
NEG_FRAMES = ["with no {t}", "without a {t}", "but no {t}", "no {t}", "without any {t}", "and no {t}", "not a {t}"]


def _typo(word: str, rng) -> str:
    if len(word) < 5:
        return word
    i = int(rng.integers(1, len(word) - 2))
    k = int(rng.integers(0, 3))
    if k == 0:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if k == 1:
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def synth_prompt(rng):
    """Return (text, setting, flag_dict) built from the template grammar."""
    setting = SETTINGS[int(rng.integers(len(SETTINGS)))]
    indoor = setting in ("cave", "dungeon", "tavern")
    flags = {f: False for f in FLAGS}
    for f in FEATURE_TERMS:
        p = 0.25
        if indoor and f in ("road", "building"):
            p = 0.04
        if setting == "tavern" and f in ("river", "lake", "bridge"):
            p = 0.03
        flags[f] = bool(rng.random() < p)
    r = rng.random()
    mod = None
    if r < 0.17:
        mod = "dense"
    elif r < 0.34:
        mod = "sparse"
    flags["dense"], flags["sparse"] = mod == "dense", mod == "sparse"
    terms = SETTING_TERMS[setting]
    head = terms[int(rng.integers(len(terms)))]
    if mod:
        head = MODIFIER_TERMS[mod][int(rng.integers(len(MODIFIER_TERMS[mod])))] + " " + head
    phrases = []
    on = [f for f in FEATURE_TERMS if flags[f]]
    if flags["bridge"] and flags["river"] and rng.random() < 0.5:
        phrases.append(f"{FEATURE_TERMS['bridge'][int(rng.integers(6))]} over a {FEATURE_TERMS['river'][int(rng.integers(7))]}")
        on = [f for f in on if f not in ("bridge", "river")]
    for f in on:
        t = FEATURE_TERMS[f][int(rng.integers(len(FEATURE_TERMS[f])))]
        phrases.append(("a " + t) if f != "clutter" else t)
    neg = []
    if rng.random() < 0.22:
        cand = [f for f in FEATURE_TERMS if not flags[f]]
        for f in rng.permutation(cand)[: int(rng.integers(1, 3))]:
            neg.append(f)
    clauses = []
    if phrases:
        rng.shuffle(phrases)
        clauses.append(f"{LINKS[int(rng.integers(len(LINKS)))]} {' and '.join(phrases) if rng.random() < 0.5 else ', '.join(phrases)}")
    if len(neg) == 2 and rng.random() < 0.5:
        t = [FEATURE_TERMS[f][int(rng.integers(len(FEATURE_TERMS[f])))] for f in neg]
        clauses.append(f"without a {t[0]} or {t[1]}")
    else:
        for f in neg:
            t = FEATURE_TERMS[f][int(rng.integers(len(FEATURE_TERMS[f])))]
            clauses.append(NEG_FRAMES[int(rng.integers(len(NEG_FRAMES)))].format(t=t))
    intro = INTROS[int(rng.integers(len(INTROS)))]
    if intro.startswith(("an ", "a ")) and head[0] in "aeiou":
        intro = "an "
    elif intro == "an ":
        intro = "a "
    text = (intro + head + " " + " ".join(clauses)).strip() + TRAILERS[int(rng.integers(len(TRAILERS)))]
    if rng.random() < 0.25:
        words = text.split()
        for _ in range(int(rng.integers(1, 3))):
            j = int(rng.integers(len(words)))
            words[j] = _typo(words[j], rng)
        text = " ".join(words)
    if rng.random() < 0.1:
        text = text.upper() if rng.random() < 0.5 else text.title()
    return text, setting, flags


def synth_dataset(n, seed):
    rng = np.random.default_rng(seed)
    rows = [synth_prompt(rng) for _ in range(n)]
    return [r[0] for r in rows], [r[1] for r in rows], np.array([[r[2][f] for f in FLAGS] for r in rows], dtype=int)


# ----------------------------------------------------------------------------- the parser
class PromptParser:
    def __init__(self, C_setting=20.0, C_flags=20.0, min_confidence=0.30):
        self.vec = FeatureUnion([
            ("word", TfidfVectorizer(preprocessor=preprocess, analyzer="word", ngram_range=(1, 2),
                                     token_pattern=r"[A-Za-z_0-9']+", sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(preprocessor=preprocess, analyzer="char_wb", ngram_range=(3, 5),
                                     sublinear_tf=True, min_df=2)),
        ])
        self.setting_clf = LogisticRegression(C=C_setting, max_iter=2000)
        self.flag_clf = OneVsRestClassifier(LogisticRegression(C=C_flags, max_iter=2000))
        self.min_confidence = min_confidence

    def fit(self, texts, settings, flag_matrix):
        X = self.vec.fit_transform(texts)
        self.setting_clf.fit(X, settings)
        self.flag_clf.fit(X, flag_matrix)
        return self

    def predict_proba(self, texts):
        X = self.vec.transform(texts)
        return self.setting_clf.predict_proba(X), self.flag_clf.predict_proba(X)

    def parse(self, text: str, cols: int, rows: int, seed: int = 0, threshold: float = 0.5):
        """Return (SceneSpec, info). info has probabilities, confidence and human-readable warnings."""
        ps, pf = self.predict_proba([text])
        ps, pf = ps[0], pf[0]
        classes = list(self.setting_clf.classes_)
        best = int(np.argmax(ps))
        setting, conf = classes[best], float(ps[best])
        warnings = []
        if not preprocess(text).strip():
            warnings.append("The description had no usable words; using a default plains map.")
            setting, conf = "plains", 0.0
        elif conf < self.min_confidence:
            warnings.append(f"Could not tell what kind of place you meant (best guess '{setting}' at {conf:.0%}); "
                            "using plains. Try naming a place such as forest, dungeon, tavern or village.")
            setting = "plains"
        flags = {f: bool(pf[i] >= threshold) for i, f in enumerate(FLAGS)}
        spec = SceneSpec(setting, flags, cols, rows, seed)
        resolved = spec.resolve()
        dropped = [f for f in FLAGS if flags[f] and not resolved.flags[f]]
        if dropped:
            warnings.append(f"Ignored features that do not fit a {setting}: {', '.join(dropped)}.")
        info = {"setting_probs": dict(zip(classes, map(float, ps))), "flag_probs": dict(zip(FLAGS, map(float, pf))),
                "confidence": conf, "warnings": warnings}
        return resolved, info

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)
