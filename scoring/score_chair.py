#!/usr/bin/env python3
"""Evaluate CHAIR (s/i), object recall, and COCO BLEU-1..4.

This is a self-contained, validation-only adaptation of
``MemVR/AIR/llava/eval/cal_chair.py``.  It intentionally reads
only ``instances_val2014.json`` and ``captions_val2014.json``.  In particular,
there is no implicit train2014 lookup, which makes a 500-image COCO subset
usable as long as both val annotation files contain that subset.

The original scorer uses NLTK's tokenizer, POS tagger, and WordNet data.  The
optional local resources belong under this directory in
``nltk_data`` and are added to NLTK's search path before evaluation.  The
scorer fails clearly if those resources are unavailable; it never substitutes
a simplified lemmatiser, because doing so would change CHAIR results.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, DefaultDict, Dict, List, Mapping, Sequence, Set, Tuple


try:
    import nltk  # type: ignore
except Exception:  # pragma: no cover - exercised only on minimal Python installs
    nltk = None


LOCAL_NLTK_DATA = Path(__file__).resolve().parent / "nltk_data"
if nltk is not None and LOCAL_NLTK_DATA.is_dir():
    # Put the project-pinned data first, ahead of a user's potentially stale
    # global nltk_data.  This makes the scorer reproducible on clean machines.
    local_nltk_data = str(LOCAL_NLTK_DATA)
    if local_nltk_data not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk_data)


# Copied from cal_chair.py's synonyms.txt.  Parsing below intentionally keeps
# the source's split(', ') behaviour, including its historical whitespace and
# case quirks, so CHAIR scores remain comparable to the original evaluator.
SYNONYMS_TXT = r'''
person, girl, boy, man, woman, kid, child, chef, baker, people, adult, rider, children, baby, worker, passenger, sister, biker, policeman, cop, officer, lady, cowboy, bride, groom, male, female, guy, traveler, mother, father, gentleman, pitcher, player, skier, snowboarder, skater, skateboarder, person, woman, guy, foreigner, child, gentleman, caller, offender, coworker, trespasser, patient, politician, soldier, grandchild, serviceman, walker, drinker, doctor, bicyclist, thief, buyer, teenager, student, camper, driver, solider, hunter, shopper, villager
bicycle, bike, bicycle, bike, unicycle, minibike, trike
car, automobile, van, minivan, sedan, suv, hatchback, cab, jeep, coupe, taxicab, limo, taxi
motorcycle, scooter,  motor bike, motor cycle, motorbike, scooter, moped
airplane, jetliner, plane, air plane, monoplane, aircraft, jet, jetliner, airbus, biplane, seaplane
bus, minibus, trolley
train, locomotive, tramway, caboose
truck, pickup, lorry, hauler, firetruck
boat, ship, liner, sailboat, motorboat, dinghy, powerboat, speedboat, canoe, skiff, yacht, kayak, catamaran, pontoon, houseboat, vessel, rowboat, trawler, ferryboat, watercraft, tugboat, schooner, barge, ferry, sailboard, paddleboat, lifeboat, freighter, steamboat, riverboat, battleship, steamship
traffic light, street light, traffic signal, stop light, streetlight, stoplight
fire hydrant, hydrant
stop sign
parking meter
bench, pew
bird, ostrich, owl, seagull, goose, duck, parakeet, falcon, robin, pelican, waterfowl, heron, hummingbird, mallard, finch, pigeon, sparrow, seabird, osprey, blackbird, fowl, shorebird, woodpecker, egret, chickadee, quail, bluebird, kingfisher, buzzard, willet, gull, swan, bluejay, flamingo, cormorant, parrot, loon, gosling, waterbird, pheasant, rooster, sandpiper, crow, raven, turkey, oriole, cowbird, warbler, magpie, peacock, cockatiel, lorikeet, puffin, vulture, condor, macaw, peafowl, cockatoo, songbird
cat, kitten, feline, tabby
dog, puppy, beagle, pup, chihuahua, schnauzer, dachshund, rottweiler, canine, pitbull, collie, pug, terrier, poodle, labrador, doggie, doberman, mutt, doggy, spaniel, bulldog, sheepdog, weimaraner, corgi, cocker, greyhound, retriever, brindle, hound, whippet, husky
horse, colt, pony, racehorse, stallion, equine, mare, foal, palomino, mustang, clydesdale, bronc, bronco
sheep, lamb, ram, lamb, goat, ewe
cow, cattle, oxen, ox, calf, cattle, holstein, heifer, buffalo, bull, zebu, bison
elephant
bear, panda
zebra
giraffe
backpack, knapsack
umbrella
handbag, wallet, purse, briefcase
tie, bow, bow tie
suitcase, suit case, luggage
frisbee
skis, ski
snowboard
sports ball, ball
kite
baseball bat
baseball glove
skateboard
surfboard, longboard, skimboard, shortboard, wakeboard
tennis racket, racket
bottle
wine glass
cup
fork
knife, pocketknife, knive
spoon
bowl, container
banana
apple
sandwich, burger, sub, cheeseburger, hamburger
orange
broccoli
carrot
hot dog
pizza
donut, doughnut, bagel
cake,  cheesecake, cupcake, shortcake, coffeecake, pancake
chair, seat, stool
couch, sofa, recliner, futon, loveseat, settee, chesterfield
potted plant, houseplant
bed
dining table, table, desk
toilet, urinal, commode, toilet, lavatory, potty
tv, monitor, televison, television
laptop, computer, notebook, netbook, lenovo, macbook, laptop computer
mouse
remote
keyboard
cell phone, mobile phone, phone, cellphone, telephone, phon, smartphone, iPhone
microwave
oven, stovetop, stove, stove top oven
toaster
sink
refrigerator, fridge, fridge, freezer
book
clock
vase
scissors
teddy bear, teddybear
hair drier, hairdryer
toothbrush
'''


# The same multi-word rules as cal_chair.py.
COCO_DOUBLE_WORDS = [
    "motor bike", "motor cycle", "air plane", "traffic light", "street light",
    "traffic signal", "stop light", "fire hydrant", "stop sign", "parking meter",
    "suit case", "sports ball", "baseball bat", "baseball glove", "tennis racket",
    "wine glass", "hot dog", "cell phone", "mobile phone", "teddy bear",
    "hair drier", "potted plant", "bow tie", "laptop computer", "stove top oven",
    "home plate", "train track",
]
# pycocoevalcap/tokenizer/ptbtokenizer.py removes these tokens after Stanford
# PTB tokenisation, before calling the COCO BLEU scorer.
COCO_PUNCTUATIONS = {
    "''", "'", "``", "`", "-LRB-", "-RRB-", "-LCB-", "-RCB-",
    ".", "?", "!", ",", ":", "-", "--", "...", ";",
}
COCO_PUNCTUATIONS_LOWER = {value.lower() for value in COCO_PUNCTUATIONS} | {"(", ")", "[", "]", "{", "}"}
ANIMAL_WORDS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal", "cub"]
VEHICLE_WORDS = ["jet", "train"]


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"missing annotation/input file: {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a JSON object in {path}, got {type(value).__name__}")
    return value


def _normalise_id(value: Any, *, where: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{where}: image_id must be an integer, got boolean {value!r}")
    try:
        image_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: image_id must be an integer, got {value!r}") from exc
    if isinstance(value, float) and value != image_id:
        raise ValueError(f"{where}: image_id must be integral, got {value!r}")
    return image_id


def load_predictions(path: Path) -> List[Dict[str, Any]]:
    """Read the requested list-of-dicts JSON/JSONL prediction format."""
    suffix = path.suffix.lower()
    rows: Any
    if suffix == ".jsonl":
        rows = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
                    rows.append(row)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"missing prediction file: {path}") from exc
    elif suffix == ".json":
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"missing prediction file: {path}") from exc
        rows = value.get("results", value) if isinstance(value, Mapping) else value
    else:
        raise ValueError(f"unsupported prediction extension {path.suffix!r}; use .jsonl or .json")

    if not isinstance(rows, list):
        raise ValueError(f"predictions must be a JSON list (or JSONL), got {type(rows).__name__}")
    output: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"prediction row {idx} must be an object")
        if "image_id" not in row or "caption" not in row:
            raise ValueError(f"prediction row {idx} must contain image_id and caption")
        caption = row["caption"]
        if not isinstance(caption, str):
            raise ValueError(f"prediction row {idx}: caption must be a string")
        output.append({"image_id": _normalise_id(row["image_id"], where=f"prediction row {idx}"), "caption": caption})
    if not output:
        raise ValueError("prediction file contains no non-empty rows")
    return output


class CaptionTokenizer:
    """The exact NLTK token/POS/WordNet path used by cal_chair.py."""

    def __init__(self, known_words: Set[str]) -> None:
        del known_words  # retained in the signature to document the inventory boundary
        if nltk is None:
            raise RuntimeError(
                "CHAIR requires the nltk Python package; install nltk before scoring"
            )
        try:
            # Check every resource used by cal_chair.py before processing any
            # annotation.  No implicit network download is allowed here.
            nltk.word_tokenize("probe")
            nltk.pos_tag(["probe"])
            from nltk.corpus import wordnet  # type: ignore
            from nltk.stem import WordNetLemmatizer  # type: ignore
            wnl = WordNetLemmatizer()
            wnl.lemmatize("dogs", pos=wordnet.NOUN)
        except Exception as exc:
            raise RuntimeError(
                "CHAIR requires NLTK punkt/punkt_tab, averaged_perceptron_tagger(_eng), "
                "and wordnet data; expected them under " + str(LOCAL_NLTK_DATA)
            ) from exc
        self._wordnet = wordnet
        self._wnl = wnl
        self.chair_backend = "nltk.word_tokenize+pos_tag+WordNetLemmatizer"
        # COCO's PTBTokenizer and NLTK's TreebankWordTokenizer agree on the
        # punctuation boundary needed by BLEU and do not need sentence models.
        self._bleu_tokenizer = nltk.tokenize.TreebankWordTokenizer()
        self.bleu_backend = "nltk.tokenize.TreebankWordTokenizer"

    def tokenize(self, text: str) -> List[str]:
        # Deliberately preserve the source call without preserve_line=True.
        return nltk.word_tokenize(text.lower())  # type: ignore[union-attr]

    def tokenize_bleu(self, text: str) -> List[str]:
        return self._bleu_tokenizer.tokenize(text.lower())

    @staticmethod
    def _wordnet_pos(tag: str, wordnet: Any) -> Any:
        if tag.startswith("J"):
            return wordnet.ADJ
        if tag.startswith("V"):
            return wordnet.VERB
        if tag.startswith("N"):
            return wordnet.NOUN
        if tag.startswith("R"):
            return wordnet.ADV
        return None

    def lemmatize(self, tokens: Sequence[str]) -> List[str]:
        tagged = nltk.pos_tag(list(tokens))  # type: ignore[union-attr]
        output = []
        for token, tag in tagged:
            pos = self._wordnet_pos(tag, self._wordnet) or self._wordnet.NOUN
            output.append(self._wnl.lemmatize(token, pos=pos))
        return output


class ChairEvaluator:
    """Val-only CHAIR evaluator matching the source implementation's rules."""

    def __init__(self, annotation_dir: Path, target_image_ids: Set[int] | None = None) -> None:
        self.annotation_dir = annotation_dir
        # Restrict expensive NLTK caption parsing to images that are actually
        # evaluated.  This is equivalent to the source scorer's aggregate
        # sums, while keeping a full 40k-image val file practical for a small
        # prediction subset.
        self.target_image_ids = set(target_image_ids) if target_image_ids is not None else None
        self.instances_path = annotation_dir / "instances_val2014.json"
        self.captions_path = annotation_dir / "captions_val2014.json"
        if not self.instances_path.exists() or not self.captions_path.exists():
            missing = [str(p) for p in (self.instances_path, self.captions_path) if not p.exists()]
            raise FileNotFoundError("missing val-only COCO annotation file(s): " + ", ".join(missing))

        self.inverse_synonym_dict: Dict[str, str] = {}
        self.mscoco_objects: Set[str] = set()
        for line in SYNONYMS_TXT.splitlines():
            variants = line.strip().split(", ")
            if not variants:
                continue
            self.mscoco_objects.update(variants)
            for variant in variants:
                self.inverse_synonym_dict[variant] = variants[0]
        self.tokenizer = CaptionTokenizer(self.mscoco_objects)

        self.double_word_dict: Dict[str, str] = {word: word for word in COCO_DOUBLE_WORDS}
        for animal_word in ANIMAL_WORDS:
            self.double_word_dict[f"baby {animal_word}"] = animal_word
            self.double_word_dict[f"adult {animal_word}"] = animal_word
        for vehicle_word in VEHICLE_WORDS:
            self.double_word_dict[f"passenger {vehicle_word}"] = vehicle_word
        self.double_word_dict.update({"bow tie": "tie", "toilet seat": "toilet", "wine glas": "wine glass"})

        self.imid_to_objects: DefaultDict[int, Set[str]] = defaultdict(set)
        self.references: DefaultDict[int, List[str]] = defaultdict(list)
        self.annotation_image_ids: Set[int] = set()
        self._load_annotations()

    def caption_to_words(self, caption: str) -> Tuple[List[str], List[str], List[int], List[str]]:
        """Return (surface object words, canonical words, indices, raw words)."""
        words = self.tokenizer.lemmatize(self.tokenizer.tokenize(caption.lower()))
        idxs_all: List[int] = []
        double_words: List[str] = []
        i = 0
        while i < len(words):
            idxs_all.append(i)
            double_word = " ".join(words[i:i + 2])
            if double_word in self.double_word_dict:
                double_words.append(self.double_word_dict[double_word])
                i += 2
            else:
                double_words.append(words[i])
                i += 1

        raw_words = double_words
        if "toilet" in double_words and "seat" in double_words:
            double_words = [word for word in double_words if word != "seat"]

        object_words = [word for word in double_words if word in self.mscoco_objects]
        object_indices = [idxs_all[idx] for idx, word in enumerate(double_words) if word in self.mscoco_objects]
        node_words = [self.inverse_synonym_dict[word] for word in object_words]
        return object_words, node_words, object_indices, raw_words

    def _load_annotations(self) -> None:
        instances = _read_json(self.instances_path)
        captions = _read_json(self.captions_path)

        for image in instances.get("images", []):
            if isinstance(image, Mapping) and "id" in image:
                image_id = _normalise_id(image["id"], where="instances.images")
                if self.target_image_ids is None or image_id in self.target_image_ids:
                    self.annotation_image_ids.add(image_id)
        for image in captions.get("images", []):
            if isinstance(image, Mapping) and "id" in image:
                image_id = _normalise_id(image["id"], where="captions.images")
                if self.target_image_ids is None or image_id in self.target_image_ids:
                    self.annotation_image_ids.add(image_id)

        categories: Dict[int, str] = {}
        for category in instances.get("categories", []):
            if isinstance(category, Mapping) and "id" in category and "name" in category:
                categories[_normalise_id(category["id"], where="instances.categories")] = str(category["name"]).strip().lower()
        for annotation in instances.get("annotations", []):
            if not isinstance(annotation, Mapping):
                continue
            image_id = _normalise_id(annotation["image_id"], where="instances.annotations")
            if self.target_image_ids is not None and image_id not in self.target_image_ids:
                continue
            self.annotation_image_ids.add(image_id)
            category_id = _normalise_id(annotation["category_id"], where="instances.annotations")
            category_name = categories.get(category_id)
            if category_name is None:
                raise ValueError(f"instances annotation references unknown category_id {category_id}")
            canonical = self.inverse_synonym_dict.get(category_name)
            if canonical is None:
                raise ValueError(f"COCO category {category_name!r} is absent from the CHAIR synonym table")
            self.imid_to_objects[image_id].add(canonical)

        for annotation in captions.get("annotations", []):
            if not isinstance(annotation, Mapping):
                continue
            image_id = _normalise_id(annotation["image_id"], where="captions.annotations")
            if self.target_image_ids is not None and image_id not in self.target_image_ids:
                continue
            caption = annotation.get("caption")
            if not isinstance(caption, str):
                raise ValueError(f"captions annotation for image {image_id} has non-string caption")
            self.annotation_image_ids.add(image_id)
            self.references[image_id].append(caption)
            _, node_words, _, _ = self.caption_to_words(caption)
            self.imid_to_objects[image_id].update(node_words)

        # Ensure images with no object annotation still have a set, preserving
        # the defaultdict behaviour of cal_chair.py without silently accepting
        # completely unknown prediction IDs.
        for image_id in self.annotation_image_ids:
            self.imid_to_objects.setdefault(image_id, set())

    def evaluate(self, predictions: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        prediction_ids = [_normalise_id(row["image_id"], where="prediction") for row in predictions]
        unknown = sorted(set(prediction_ids) - self.annotation_image_ids)
        if unknown:
            preview = ", ".join(map(str, unknown[:10]))
            suffix = " ..." if len(unknown) > 10 else ""
            raise ValueError(f"prediction image_id(s) not present in val annotations: {preview}{suffix}")
        missing_refs = sorted({image_id for image_id in prediction_ids if not self.references.get(image_id)})
        if missing_refs:
            preview = ", ".join(map(str, missing_refs[:10]))
            suffix = " ..." if len(missing_refs) > 10 else ""
            raise ValueError(f"captions_val2014.json has no reference caption for image_id(s): {preview}{suffix}")

        num_caps = len(predictions)
        num_hallucinated_caps = 0
        hallucinated_word_count = 0
        coco_word_count = 0
        len_caps = 0
        num_recall_gt_objects = 0
        num_gt_objects = 0
        sentences: List[Dict[str, Any]] = []
        bleu_pairs: List[Tuple[List[str], List[List[str]]]] = []

        for row in predictions:
            image_id = _normalise_id(row["image_id"], where="prediction")
            caption = str(row["caption"])
            words, node_words, idxs, raw_words = self.caption_to_words(caption)
            gt_objects = self.imid_to_objects[image_id]
            hallucinated_words: List[Tuple[str, str]] = []
            hallucination_idxs: List[int] = []
            recall_gt_objects: Set[str] = set()
            for word, node_word, idx in zip(words, node_words, idxs):
                if node_word not in gt_objects:
                    hallucinated_word_count += 1
                    hallucinated_words.append((word, node_word))
                    hallucination_idxs.append(idx)
                else:
                    recall_gt_objects.add(node_word)

            hallucinated = bool(hallucinated_words)
            num_hallucinated_caps += int(hallucinated)
            coco_word_count += len(node_words)
            len_caps += len(raw_words)
            num_gt_objects += len(gt_objects)
            num_recall_gt_objects += len(recall_gt_objects)
            sentence_chairs_i = len(hallucinated_words) / float(len(words)) if words else 0.0
            sentence_recall = len(recall_gt_objects) / float(len(gt_objects)) if gt_objects else 0.0

            refs = self.references[image_id]
            bleu_hyp = bleu_tokenize(caption, self.tokenizer)
            bleu_refs = [bleu_tokenize(reference, self.tokenizer) for reference in refs]
            bleu_pairs.append((bleu_hyp, bleu_refs))
            sentences.append({
                "image_id": image_id,
                "caption": caption,
                "mscoco_hallucinated_words": [list(pair) for pair in hallucinated_words],
                "mscoco_gt_words": sorted(gt_objects),
                "mscoco_generated_words": node_words,
                "hallucination_idxs": hallucination_idxs,
                "words": raw_words,
                "caption_length": len(raw_words),
                "metrics": {
                    "CHAIRs": int(hallucinated),
                    "CHAIRi": sentence_chairs_i,
                    "Recall": sentence_recall,
                    # Kept at the source's per-sentence value for output
                    # compatibility; aggregate Len is reported below.
                    "Len": 0,
                },
            })

        bleu = coco_bleu(bleu_pairs)
        overall = {
            "CHAIRs": num_hallucinated_caps / float(num_caps) if num_caps else 0.0,
            "CHAIRi": hallucinated_word_count / float(coco_word_count) if coco_word_count else 0.0,
            "Recall": num_recall_gt_objects / float(num_gt_objects) if num_gt_objects else 0.0,
            # cal_chair.py's compatibility field is 0.01 * average raw words.
            "Len": 0.01 * len_caps / float(num_caps) if num_caps else 0.0,
            "Bleu_1": bleu[0],
            "Bleu_2": bleu[1],
            "Bleu_3": bleu[2],
            "Bleu_4": bleu[3],
        }
        return {
            "overall_metrics": overall,
            "sentences": sentences,
            "definitions": {
                "CHAIRs": "fraction of evaluated captions containing at least one generated MSCOCO object absent from that image's GT object set",
                "CHAIRi": "hallucinated generated MSCOCO object mentions divided by all generated MSCOCO object mentions",
                "Recall": "sum over images of |unique generated GT objects| divided by sum over images of |unique GT objects|",
                "Len": "cal_chair.py compatibility field: 0.01 times the mean number of raw caption tokens",
                "Bleu_1..Bleu_4": "COCO caption BLEU corpus scores after lower-cased PTB-compatible tokenisation; max-reference n-gram clipping, closest reference length, cumulative geometric mean through n, and brevity penalty",
            },
            "metadata": {
                "annotation_split": "val2014",
                "instances_file": str(self.instances_path),
                "captions_file": str(self.captions_path),
                "num_predictions": num_caps,
                "num_annotation_images": len(self.annotation_image_ids),
                "chair_tokenizer": self.tokenizer.chair_backend,
                "bleu_tokenizer": self.tokenizer.bleu_backend,
                "nltk_download_attempted": False,
            },
        }


def bleu_tokenize(text: str, tokenizer: CaptionTokenizer) -> List[str]:
    """COCO's PTB tokenizer is lower-cased; TreebankWordTokenizer is the local implementation."""
    return [token.lower() for token in tokenizer.tokenize_bleu(text) if token.lower() not in COCO_PUNCTUATIONS_LOWER]


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter[Tuple[str, ...]]:
    return Counter(tuple(tokens[idx:idx + n]) for idx in range(len(tokens) - n + 1))


def coco_bleu(pairs: Sequence[Tuple[Sequence[str], Sequence[Sequence[str]]]]) -> List[float]:
    """Reproduce pycocoevalcap's ``BleuScorer.compute_score('closest')``."""
    n = 4
    tiny = 1e-15
    small = 1e-9
    total_testlen = 0
    total_reflen = 0.0
    total_guess = [0] * n
    total_correct = [0] * n

    for hypothesis, references in pairs:
        if not references:
            raise ValueError("each evaluated image must have at least one reference caption")
        testlen = len(hypothesis)
        reflens = [len(reference) for reference in references]
        # Python's tuple ordering reproduces min((abs(delta), ref_len), ...),
        # including the shorter-reference tie break used by COCO.
        reflen = min((abs(ref_len - testlen), ref_len) for ref_len in reflens)[1]
        total_testlen += testlen
        total_reflen += reflen
        for order in range(1, n + 1):
            guess = max(0, testlen - order + 1)
            total_guess[order - 1] += guess
            hyp_counts = _ngram_counts(hypothesis, order)
            ref_max_counts: Counter[Tuple[str, ...]] = Counter()
            for reference in references:
                for gram, count in _ngram_counts(reference, order).items():
                    ref_max_counts[gram] = max(ref_max_counts[gram], count)
            total_correct[order - 1] += sum(min(ref_max_counts[gram], count) for gram, count in hyp_counts.items())

    if not pairs:
        return [0.0] * n
    scores: List[float] = []
    cumulative = 1.0
    for order in range(n):
        cumulative *= (total_correct[order] + tiny) / (total_guess[order] + small)
        scores.append(cumulative ** (1.0 / (order + 1)))
    ratio = (total_testlen + tiny) / (total_reflen + small) if total_reflen else 0.0
    if ratio < 1.0:
        brevity_penalty = math.exp(1.0 - 1.0 / ratio) if ratio > 0 else 0.0
        scores = [score * brevity_penalty for score in scores]
    return scores


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Val-only CHAIR and COCO BLEU-1..4 scorer")
    parser.add_argument("--annotations", required=True, type=Path, help="directory with instances_val2014.json and captions_val2014.json")
    parser.add_argument("--input", required=True, type=Path, help="JSONL/JSON predictions with image_id and caption")
    parser.add_argument("--output", required=True, type=Path, help="output JSON path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        predictions = load_predictions(args.input)
        evaluator = ChairEvaluator(args.annotations, target_image_ids={int(row["image_id"]) for row in predictions})
        result = evaluator.evaluate(predictions)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"score_chair.py: error: {exc}", file=sys.stderr)
        return 2

    metrics = result["overall_metrics"]
    print(f"CHAIRs: {metrics['CHAIRs']:.6f}")
    print(f"CHAIRi: {metrics['CHAIRi']:.6f}")
    print(f"Recall: {metrics['Recall']:.6f}")
    for key in ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"):
        print(f"{key}: {metrics[key]:.6f}")
    print(f"Wrote {args.output} ({len(result['sentences'])} sentence details)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
