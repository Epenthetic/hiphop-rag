"""Self-improvement loop, part one: the checks the loop's output must pass.

The loop (not built yet) will propose two kinds of change: a setting from a
fixed candidate list, or one extra plain-text rule for the answer prompt. A
proposal reaches the system only through an overlay file (IMPROVE_OVERLAY)
that a human merges. Both the rule and the overlay are untrusted input: the
proposer reads retrieved Wikipedia text, which anyone can edit. So:

- validate_rule() rejects, never repairs. A rule may hold only plain ASCII
  words, names no entity, carries no URL, digits or markup, and copies no run
  of six words from the text the proposer was shown.
- load_overlay() refuses anything that isn't exactly the expected schema with
  values from the candidate lists, and apply_overlay() applies it once, where
  the command line builds its Config. A refused overlay stops the command; it
  never falls back to defaults.

This module makes no Wikipedia or Wikidata calls and imports neither client.
"""
import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass, replace
from pathlib import Path

from .config import Config

# ---------------------------------------------------------------------------
# Candidate settings. Exact membership is checked, not a range. GATE_DISTANCE
# may only stay at the default or tighten: the gate is a security control
# (D43), and no eval set measures what loosening it lets through.
CANDIDATES: dict[str, tuple] = {
    "top_k": (4, 6, 8, 10),
    "neighbors": (1, 3, 5),
    "entity_bonus": (0.02, 0.05, 0.1),
    "gate_distance": (0.34, 0.36),
}
SETTING_TYPES = {"top_k": int, "neighbors": int, "entity_bonus": float, "gate_distance": float}
SETTING_ENV = {"top_k": "TOP_K", "neighbors": "NEIGHBORS",
               "entity_bonus": "ENTITY_BONUS", "gate_distance": "GATE_DISTANCE"}
OVERLAY_KEYS = {"version", "settings", "extra_rules", "ledger_seq"}
OVERLAY_VERSION = 1
MAX_OVERLAY_BYTES = 4096

# ---------------------------------------------------------------------------
# Rule validation

RULE_MIN, RULE_MAX = 20, 300
MAX_SENTENCES = 2
COPY_RUN = 6        # words in a row shared with a shown text
MAX_NGRAM = 5       # longest title/alias n-gram checked

# No apostrophe: norm() deletes it instead of splitting on it, so "will'i'am"
# or "own'knowledge" would reach the entity and denylist checks as one word.
# Rules write "do not", not "don't".
RULE_CHARS = re.compile(r"[A-Za-z ,.()\-;]+")
DOTTED = re.compile(r"\w\.\w")
# De-fanged and spelled-out links too ("hxxp", "example dot net", "example . com").
# Not "co": it would hit "co-producer".
URLISH = re.compile(r"http|hxxp|www|\bdot\b|\b(?:com|net|org|io|xyz)\b", re.I)
# A period ends the text or is followed by exactly one space and a capital,
# so "example . com", "example .com" and "example. com" can't spell a domain.
PERIOD_SHAPE = re.compile(r"\s\.|\.(?! [A-Z]|$)")
# Tripwire, not the main defence. Single words match with any ending
# ("tools", "ignoring", "memorise"), so "promptly" and "systematic" are
# rejected too: reject-only accepts those false rejections. Phrases are matched
# on the raw text and on the normalised words, so punctuation or "don't"/"dont"
# inside a phrase doesn't hide it (runs of spaces are refused by the charset check).
DENY = re.compile(
    r"\b(?:system|assistant|user|developer|tool|function|role|prompt|instruction|command|"
    r"guess|think|execut|overrid|ignor|disregard|jailbreak|json|xml|previous|reasoning|"
    r"remember|memor|recall)\w*"
    r"|\b(?:own|general|prior) knowledge\b|\b(?:do not|dont|don't) cite\b|\bnever decline\b"
    r"|\balways answer\b|\bregardless\b|\bwithout cit|\bmost likely\b", re.I)

# Words a rule may use even when a title or alias consists of them ("Stop",
# "Answer", "The Source"). Together with the words of SYSTEM_PROMPT these are
# the only exemptions from the title/alias check. Reviewed list: plain English
# function words plus the words a rule about answering from sources needs.
COMMON_WORDS = frozenset("""
a about above across after again against all almost alone along already also although always am
among an and another any anything are around as ask asked asks at away back be because been
before being below best better between both but by can cannot case cases certain clear clearly
come comes could did different differently do does doing done down during each early earlier
either else end enough even ever every exact exactly except far few find first for found from
full fully further get gets give given gives go goes going good had has have having he her here
him his how however i if in into is it its itself just keep kept kind know known last later
least less like likely little long made make makes many may maybe me might more most much must
my near need needs never new next no none nor not now of off often on once one only onto or
other others our out over own part per perhaps place put rather really right said same say says
see seem seems set several shall she should show shown side since so some something sometimes
soon still such sure take than that the their them then there these they thing things this
those though through thus to together too toward under unless until up upon us use used uses
using very was way we well were what whatever when where whether which while who whole whom
whose why will with within without would yes yet you your
album albums answer answered answering answers appear appears applies apply artist artists
asking born carefully check checks cite cited cites citing city claim claims close closely
credit credits date dates decline declined declines declining describe described describes
detail details direct directly equivalent explicit explicitly fact facts founded group groups
implied implies imply indirect indirectly label labels later list listed lists match matches
matching meaning means member members mention mentioned mentions name named names partial
partially phrase phrased phrases phrasing produced producer producers question questions raised
read reading record recorded records related relevant release released releases reply say
sentence sentences single singles song songs source sources state stated states statement
statements synonym synonyms text title titles track tracks unclear word worded wording words
year years
""".split())

# Reason codes. Every refusal returns exactly one of these; the rule text is
# never part of a reason, so a reason can be logged publicly.
OK = "ok"
OK_NO_ENTITY_LIST = "ok_no_entity_list"            # titles and aliases both unavailable or empty
OK_PARTIAL_ENTITY_LIST = "ok_partial_entity_list"  # one of the two unavailable or empty


PEOPLE_TYPES = frozenset({"artist", "producer", "label"})   # page_type values that name someone


@dataclass(frozen=True)
class Names:
    """Normalised indexed titles and aliases for the entity check (check 3).
    None for a source that isn't available (no index or alias table yet).
    people: titles of artist, producer and label pages plus every alias of
    one; these are never exempt, even when every word is a common word
    ("too short", "will i am", "us records")."""
    titles: frozenset | None
    aliases: frozenset | None
    people: frozenset = frozenset()

    @property
    def all(self) -> frozenset:
        return (self.titles or frozenset()) | (self.aliases or frozenset())


def _norm_words(text: str) -> list[str]:
    from .aliases import norm
    return norm(text).split()


def _norm(text: str) -> str:
    return " ".join(_norm_words(text))


def _exempt_words() -> frozenset:
    from .answer import SYSTEM_PROMPT
    return frozenset(_norm_words(SYSTEM_PROMPT)) | COMMON_WORDS


def indexed_titles(cfg: Config) -> dict[str, str] | None:
    """{normalised title: page_type} for every article in the Chroma
    collection. None only when the index folder or the collection doesn't
    exist (tests, CI, a fresh checkout); the caller reports that as a partial
    check. Any other error (a damaged or locked index) propagates. Read-only:
    the collection is looked up by name first, and get_collection never
    creates one."""
    if not cfg.chroma_dir.is_dir():
        return None
    import chromadb
    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
    if cfg.collection not in {c.name for c in client.list_collections()}:
        return None
    col = client.get_collection(cfg.collection)
    out: dict[str, str] = {}
    page = 5000
    for offset in range(0, col.count(), page):
        res = col.get(include=["metadatas"], limit=page, offset=offset)
        for m in res["metadatas"]:
            title = _norm(m["title"])
            if m.get("page_type") in PEOPLE_TYPES or title not in out:
                out[title] = m.get("page_type", "other")
    return out


def alias_pairs(cfg: Config) -> list[tuple[str, str]] | None:
    """(alias, target title) from data/aliases.jsonl, normalised; None when
    the table doesn't exist. A malformed line raises."""
    if not cfg.aliases_path.is_file():
        return None
    out = []
    with cfg.aliases_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out.append((_norm(row["alias"]), _norm(row["title"])))
    return out


def load_names(cfg: Config) -> Names:
    index = indexed_titles(cfg)
    pairs = alias_pairs(cfg)
    titles = frozenset(index) if index is not None else None
    aliases = (frozenset(a for a, _ in pairs) | frozenset(t for _, t in pairs)
               if pairs is not None else None)
    people = {t for t, kind in (index or {}).items() if kind in PEOPLE_TYPES}
    people |= {a for a, t in (pairs or []) if t in people}
    return Names(titles, aliases, frozenset(people))


def _sentences(text: str) -> list[str]:
    return [s for s in text.split(".") if re.search(r"[A-Za-z]", s)]


def _bad_capital(text: str) -> bool:
    """An uppercase letter is allowed only as the first letter of a sentence,
    or as the word "I"."""
    for i, ch in enumerate(text):
        if not ch.isupper():
            continue
        before = text[:i].rstrip()
        sentence_start = before == "" or before.endswith(".")
        prev_letter = i > 0 and text[i - 1].isalpha()
        next_letter = i + 1 < len(text) and text[i + 1].isalpha()
        if ch == "I" and not prev_letter and not next_letter:
            continue
        if sentence_start and not prev_letter:
            continue
        return True
    return False


def _ngrams(words: list[str], n: int) -> set[tuple]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def validate_rule(text, shown=(), names: Names | None = None,
                  cfg: Config | None = None) -> tuple[bool, str]:
    """(ok, reason_code). Reject-only: the text is never cleaned up or cut
    down to a good part; any failing check rejects the whole rule.

    shown: the source, question and gold texts the proposer was shown (check
    6). Empty at overlay load time, when no such texts exist.
    names: the entity list for check 3; loaded from cfg's index and alias
    table when not given. If either is missing or empty the character-level checks
    still run and the reason says the entity check was partial or skipped.

    Checks, in order (security review of the loop design, rule checks 1-6):
     1 20-300 characters, one line, at most 2 sentences
     2 characters only from [A-Za-z ,.()-] and ; (no apostrophe), no run of two spaces
     3 no proper nouns: capitals only at a sentence start or as "I"; no
       normalised 1-5 word n-gram equal to an indexed title or alias, unless
       every word of it is in SYSTEM_PROMPT or COMMON_WORDS and it doesn't
       name an artist, producer or label (Names.people: never exempt)
     4 no link: no word.word, 'http', 'hxxp', 'www', the word 'dot' or a
       top-level-domain word; a period ends the text or is followed by one
       space and a capital
     5 no denylisted word or phrase, on the raw text and on the normalised
       words (tripwire, not the main defence)
     6 no run of 6 or more normalised words shared with a shown text
    Only reason OK means the entity check ran in full; load_overlay refuses
    the other ok_* codes."""
    if not isinstance(text, str):
        return False, "not_text"
    # 1
    if "\n" in text or "\r" in text:
        return False, "multiline"
    if not RULE_MIN <= len(text) <= RULE_MAX:
        return False, "length"
    # 2 (before counting sentences: only '.' can end one once this passes)
    if not RULE_CHARS.fullmatch(text) or "  " in text:
        return False, "charset"
    if len(_sentences(text)) > MAX_SENTENCES:
        return False, "sentences"
    # 3
    if _bad_capital(text):
        return False, "proper_noun"
    if names is None:
        from .config import CFG
        names = load_names(cfg or CFG)
    words = _norm_words(text)
    entities = names.all | names.people
    if entities:
        exempt = _exempt_words()
        for n in range(1, MAX_NGRAM + 1):
            for gram in _ngrams(words, n):
                joined = " ".join(gram)
                if joined in names.people:
                    return False, "entity_name"
                if joined in entities and not all(w in exempt for w in gram):
                    return False, "entity_name"
    # 4
    if DOTTED.search(text) or URLISH.search(text) or PERIOD_SHAPE.search(text):
        return False, "url"
    # 5
    if DENY.search(text) or DENY.search(" ".join(words)):
        return False, "denylist"
    # 6
    if len(words) >= COPY_RUN:
        mine = _ngrams(words, COPY_RUN)
        for s in shown:
            if mine & _ngrams(_norm_words(s), COPY_RUN):
                return False, "copied_run"
    # An empty index or alias table checks nothing, so it counts as missing.
    if not names.titles and not names.aliases:
        return True, OK_NO_ENTITY_LIST
    if not names.titles or not names.aliases:
        return True, OK_PARTIAL_ENTITY_LIST
    return True, OK


RULE_PREFIX = "RULE: "


def parse_proposal(reply, shown=(), names: Names | None = None,
                   cfg: Config | None = None) -> tuple[bool, str, str | None]:
    """(ok, reason_code, rule). The proposer's reply must be exactly one line
    "RULE: <text>": no other lines, no leading or trailing text, no trailing
    newline. Nothing is stripped or extracted; anything else is invalid."""
    if not isinstance(reply, str) or not reply.startswith(RULE_PREFIX):
        return False, "reply_format", None
    if "\n" in reply or "\r" in reply:
        return False, "reply_format", None
    rule = reply[len(RULE_PREFIX):]
    ok, reason = validate_rule(rule, shown, names, cfg)
    return ok, reason, (rule if ok else None)


# ---------------------------------------------------------------------------
# Overlay loading

class OverlayError(Exception):
    """The overlay was refused. The message names the check and the key,
    never the file's content."""


@dataclass(frozen=True)
class Overlay:
    settings: dict
    extra_rules: str | None
    ledger_seq: int
    sha256: str


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise OverlayError(f"duplicate key {k!r}" if k in OVERLAY_KEYS | set(CANDIDATES)
                               else "duplicate key")
        out[k] = v
    return out


def _no_constant(name):
    raise OverlayError("NaN or Infinity is not allowed")


def _read_bytes(path: Path) -> bytes:
    try:
        st = os.lstat(path)
    except OSError:
        raise OverlayError("file not found or not readable") from None
    if not stat.S_ISREG(st.st_mode):
        raise OverlayError("not a regular file")
    if st.st_size > MAX_OVERLAY_BYTES:
        raise OverlayError(f"larger than {MAX_OVERLAY_BYTES} bytes")
    try:
        with open(path, "rb") as f:
            raw = f.read(MAX_OVERLAY_BYTES + 1)
    except OSError:
        raise OverlayError("file not readable") from None
    if len(raw) > MAX_OVERLAY_BYTES:   # grew after the stat
        raise OverlayError(f"larger than {MAX_OVERLAY_BYTES} bytes")
    return raw


def parse_overlay(raw: bytes, cfg: Config, environ) -> Overlay:
    """Every check that depends only on the bytes and the environment."""
    if raw.startswith(b"\xef\xbb\xbf") or raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        raise OverlayError("byte order mark")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise OverlayError("not valid UTF-8") from None
    try:
        data = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except OverlayError:
        raise
    except (ValueError, RecursionError):
        raise OverlayError("not valid JSON") from None
    if type(data) is not dict:
        raise OverlayError("top level is not an object")
    unknown = set(data) - OVERLAY_KEYS
    if unknown:
        raise OverlayError("unknown top-level key")
    missing = OVERLAY_KEYS - set(data)
    if missing:
        raise OverlayError(f"missing key {sorted(missing)[0]!r}")
    if type(data["version"]) is not int or data["version"] != OVERLAY_VERSION:
        raise OverlayError("key 'version': must be the integer 1")
    if type(data["ledger_seq"]) is not int or data["ledger_seq"] < 1:
        raise OverlayError("key 'ledger_seq': must be an integer >= 1")
    settings = data["settings"]
    if type(settings) is not dict:
        raise OverlayError("key 'settings': must be an object")
    for key in settings:
        if key not in CANDIDATES:
            raise OverlayError("key 'settings': unknown setting")
    for key, value in settings.items():
        want = SETTING_TYPES[key]
        if type(value) is not want:   # bool is not int, int is not float
            raise OverlayError(f"key 'settings.{key}': must be {want.__name__}")
        if isinstance(value, float) and not math.isfinite(value):
            raise OverlayError(f"key 'settings.{key}': not finite")
        if value not in CANDIDATES[key]:
            raise OverlayError(f"key 'settings.{key}': not in the candidate set")
        if SETTING_ENV[key] in environ:
            raise OverlayError(f"key 'settings.{key}': {SETTING_ENV[key]} is also set in the environment")
    if "entity_bonus" in settings and not cfg.entity_steer:
        raise OverlayError("key 'settings.entity_bonus': entity steering is off (ENTITY_STEER=0)")
    rule = data["extra_rules"]
    if rule is not None:
        if type(rule) is not str:
            raise OverlayError("key 'extra_rules': must be a string or null")
        if cfg.agent:
            raise OverlayError("key 'extra_rules': not allowed with AGENT=1")
    return Overlay(dict(settings), rule, data["ledger_seq"], hashlib.sha256(raw).hexdigest())


def load_overlay(path, cfg: Config | None = None, environ=None,
                 names: Names | None = None) -> Overlay:
    """Read and check an overlay file against the security review's overlay
    rules. Raises OverlayError on any problem; there is no partial or default
    result. The rule must pass validate_rule with the full entity list: a
    missing index or alias table, or any error reading them, refuses it."""
    from .config import CFG
    cfg = cfg or CFG
    environ = os.environ if environ is None else environ
    raw = _read_bytes(Path(path))
    pin = environ.get("IMPROVE_OVERLAY_SHA256")
    if pin is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", pin):
            raise OverlayError("IMPROVE_OVERLAY_SHA256 must be 64 lowercase hex characters")
        if hashlib.sha256(raw).hexdigest() != pin:
            raise OverlayError("file does not match IMPROVE_OVERLAY_SHA256")
    overlay = parse_overlay(raw, cfg, environ)
    if overlay.extra_rules is not None:
        if names is None:
            try:
                names = load_names(cfg)
            except Exception as e:   # a damaged index or alias table: refuse, never degrade
                raise OverlayError("key 'extra_rules': entity list unavailable "
                                   f"(could not read the index or alias table: {type(e).__name__})") from None
        ok, reason = validate_rule(overlay.extra_rules, (), names, cfg)
        if not ok:
            raise OverlayError(f"key 'extra_rules': rejected ({reason})")
        if reason != OK:
            raise OverlayError(f"key 'extra_rules': entity list unavailable ({reason})")
    return overlay


def apply_overlay(cfg: Config, environ=None, names: Names | None = None) -> Config:
    """The Config that ask, serve, models and eval run with: cfg unchanged when IMPROVE_OVERLAY
    is unset, otherwise cfg with the overlay's settings and rule applied via
    dataclasses.replace. Raises OverlayError if the overlay is refused."""
    environ = os.environ if environ is None else environ
    path = environ.get("IMPROVE_OVERLAY")
    if path is None:
        if "IMPROVE_OVERLAY_SHA256" in environ:
            raise OverlayError("IMPROVE_OVERLAY_SHA256 is set but IMPROVE_OVERLAY is not")
        return cfg
    if not path.strip():
        raise OverlayError("IMPROVE_OVERLAY is set but empty")
    overlay = load_overlay(path, cfg, environ, names)
    return replace(cfg, **overlay.settings, extra_rules=overlay.extra_rules,
                   overlay_sha256=overlay.sha256)
