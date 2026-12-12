"""Core tables for the perfect-lip-reader ceiling study.

Words -> phonemes (CMUdict, g2p for unknown words) -> mouth-shape classes (visemes).
Two words are look-alikes under a map when their viseme sequences are identical.
"""
import os
import re
import functools

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")

# ---------------------------------------------------------------- viseme maps
# Lee and Yook 2002, as printed in Fenghour et al. 2020 (arXiv 2012.07528, Table 1).
LEE = {
    "P": "p b m", "T": "t d s z th dh", "K": "k g n ng l y hh", "CH": "ch jh sh zh",
    "F": "f v", "W": "r w",
    "IY": "iy ih", "EY": "eh ey ae", "AA": "aa aw ay ah", "AO": "ao oy ow",
    "UH": "uh uw", "ER": "er",
}
# Jeffers and Barley 1971, as tabulated in Bear and Harvey 2017 (arXiv 1805.02934).
# /y/ and /hh/ are not in that table; they are placed with the open vowels (our choice).
JEFFERS = {
    "A": "f v", "B": "r w", "C": "p b m", "E": "th dh", "F": "ch jh sh zh", "H": "s z",
    "J": "d l n t", "K": "g k ng",
    "V1": "aa ae ah ay eh ey ih iy y hh", "V2": "oy ao", "V3": "aw", "V4": "er ow uh uw",
}
# Our own finer map (22 classes): a very skilled reader who sees place of articulation.
FINE = {
    "P": "p b m", "F": "f v", "TH": "th dh", "T": "t d n l", "S": "s z", "CH": "ch jh sh zh",
    "K": "k g ng hh", "Y": "y", "R": "r", "W": "w",
    "IY": "iy", "IH": "ih", "EH": "eh ae", "EY": "ey", "AA": "aa ah", "AY": "ay", "AW": "aw",
    "AO": "ao", "OW": "ow", "OY": "oy", "UH": "uh uw", "ER": "er",
}
# Our own coarse map (8 classes): only lips and jaw opening are seen.
COARSE = {
    "P": "p b m", "F": "f v", "W": "r w", "C": "t d s z th dh k g n ng l y hh ch jh sh zh",
    "V1": "iy ih eh ey ae", "V2": "aa aw ay ah", "V3": "ao oy ow uh uw", "V4": "er",
}
PHONES = ("aa ae ah ao aw ay b ch d dh eh er ey f g hh ih iy jh k l m n ng ow oy p r s sh "
          "t th uh uw v w y z zh").split()
PHONEME = {p.upper(): p for p in PHONES}  # identity: only true homophones collide

# The printed Lee and Yook table has 13 visemes: it lists "ah" both in AA and in a class of
# its own (AH). lee12 keeps "ah" in AA (12 classes); lee13 gives it its own class.
LEE13 = dict(LEE, AA="aa aw ay", AH="ah")
# Jeffers and Barley as printed in Cappelletta and Harte (2012) has 11 visemes: r and w share
# a class with er, ow, uh, uw. jeffers12 splits that class into consonants and vowels.
JEFFERS11 = {k: v for k, v in JEFFERS.items() if k != "V4"}
JEFFERS11["B"] = "r w er ow uh uw"
MAPS = {"phoneme39": PHONEME, "fine22": FINE, "lee13": LEE13, "lee12": LEE, "jeffers12": JEFFERS,
        "jeffers11": JEFFERS11, "coarse8": COARSE}


def _invert(m):
    inv = {}
    for cls, phones in m.items():
        for p in phones.split():
            assert p not in inv, (p, cls)
            inv[p] = cls
    missing = [p for p in PHONES if p not in inv]
    assert not missing, missing
    return inv


INV = {name: _invert(m) for name, m in MAPS.items()}


def viseme_key(pron, map_name):
    inv = INV[map_name]
    return " ".join(inv[p] for p in pron)


# ---------------------------------------------------------------- pronunciation
LETTERS = {
    "a": "ey", "b": "b iy", "c": "s iy", "d": "d iy", "e": "iy", "f": "eh f", "g": "jh iy",
    "h": "ey ch", "i": "ay", "j": "jh ey", "k": "k ey", "l": "eh l", "m": "eh m", "n": "eh n",
    "o": "ow", "p": "p iy", "q": "k y uw", "r": "aa r", "s": "eh s", "t": "t iy", "u": "y uw",
    "v": "v iy", "w": "d ah b ah l y uw", "x": "eh k s", "y": "w ay", "z": "z iy",
}


@functools.lru_cache(maxsize=1)
def cmudict():
    d = {}
    with open(os.path.join(RAW, "cmudict.dict"), encoding="utf-8") as f:
        for line in f:
            line = line.split(" #")[0].strip()
            if not line:
                continue
            parts = line.split()
            w = re.sub(r"\(\d+\)$", "", parts[0]).lower()
            if not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", w):
                continue
            pron = tuple(re.sub(r"\d", "", p).lower() for p in parts[1:])
            d.setdefault(w, [])
            if pron not in d[w]:
                d[w].append(pron)
    return d


@functools.lru_cache(maxsize=1)
def _g2p():
    from g2p_en import G2p
    return G2p()


@functools.lru_cache(maxsize=None)
def g2p_pron(word):
    phones = _g2p().predict(word)
    return tuple(re.sub(r"\d", "", p).lower() for p in phones if re.sub(r"\d", "", p).lower() in PHONES)


def prons(word):
    """All pronunciations of a word; CMUdict first, g2p for unknown words."""
    d = cmudict()
    if word in d:
        return d[word]
    p = g2p_pron(word)
    return [p] if p else []


# ---------------------------------------------------------------- text -> spoken words
_num_re = re.compile(r"^\d+(?:[.,]\d+)*$")


def _num_words(tok):
    from num2words import num2words
    tok = tok.replace(",", "")
    try:
        if "." in tok:
            a, b = tok.split(".", 1)
            out = num2words(int(a)).replace("-", " ").replace(",", "").split()
            out += ["point"] + [num2words(int(ch)) for ch in b]
            return out
        n = int(tok)
        if n > 10**9:
            return None
        return num2words(n).replace("-", " ").replace(",", "").split()
    except Exception:
        return None


def _camel_split(s):
    return re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", s)


def spoken_words(raw):
    """Turn typed text into the words a person would say.

    Returns a list of (word, category) with category in
    word | number | ident | acronym, or None when the text cannot be read aloud simply.
    """
    d = cmudict()
    out = []
    for tok in raw.split():
        tok = tok.strip("\"“”‘’`()[]{}<>,;:!?*…")
        tok = tok.replace("’", "'")
        tok = tok.rstrip(".").strip("'-_/")
        if not tok:
            continue
        if _num_re.match(tok):
            nw = _num_words(tok)
            if nw is None:
                return None
            out += [(w, "number") for w in nw]
            continue
        if re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)*", tok):
            low = tok.lower()
            if low in d:
                out.append((low, "word"))
            elif tok.isupper() and len(tok) <= 5:
                out += [(ch, "acronym") for ch in low]
            elif re.search(r"[a-z][A-Z]", tok):
                for part in _camel_split(tok):
                    out.append((part.lower(), "ident"))
            elif not re.search(r"[aeiouy]", low) and len(low) <= 5:
                out += [(ch, "acronym") for ch in low]
            else:
                out.append((low, "word"))
            continue
        # mixed token: file names, snake_case, paths, things with digits or hyphens
        hyphen_only = re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)+", tok) is not None
        cat = "word" if hyphen_only else "ident"
        parts = re.findall(r"[A-Za-z]+|\d+", tok)
        if not parts or len(parts) > 6:
            return None
        for part in parts:
            if part.isdigit():
                nw = _num_words(part)
                if nw is None:
                    return None
                out += [(w, "number") for w in nw]
            else:
                for sub in _camel_split(part) or [part]:
                    low = sub.lower()
                    if low in d:
                        out.append((low, cat))
                    elif len(low) <= 3 or not re.search(r"[aeiouy]", low):
                        out += [(ch, "acronym") for ch in low]
                    else:
                        out.append((low, cat))
    return out


# ---------------------------------------------------------------- lexicon
@functools.lru_cache(maxsize=None)
def general_lexicon(n=60000):
    """Top-n English words by frequency that have a CMUdict pronunciation, plus letters."""
    from wordfreq import top_n_list
    d = cmudict()
    words = [w for w in top_n_list("en", n) if w in d]
    return frozenset(words) | frozenset(LETTERS)


@functools.lru_cache(maxsize=None)
def zipf(word):
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en")


def word_prons(word):
    if len(word) == 1 and word in LETTERS:
        ps = [tuple(LETTERS[word].split())]
        if word in ("a", "i"):
            ps = list(cmudict().get(word, [])) + ps
        return ps
    return prons(word)


def build_index(lexicon, map_name):
    """viseme key -> sorted list of look-alike words (most frequent first)."""
    idx = {}
    for w in lexicon:
        for p in word_prons(w):
            if not p:
                continue
            idx.setdefault(viseme_key(p, map_name), set()).add(w)
    return {k: sorted(v, key=lambda w: -zipf(w)) for k, v in idx.items()}


def true_key(word, map_name):
    ps = word_prons(word)
    if not ps:
        return None
    return viseme_key(ps[0], map_name)
