"""Centralized fuzzy PokerDom chat lexicon for shadow diagnostics.

Matching is based on semantic anchor groups, not equality with a complete OCR
line.  This allows actor prefixes, amounts, visual wrapping and familiar
Latin/Cyrillic OCR drift to coexist without turning the lexicon into a second
production parser.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any, Iterable, Sequence

from .models import (
    ACTION_TYPES,
    ALL_IN_TYPES,
    PAYOUT_TYPES,
    STREET_TYPES,
    SemanticCandidate,
    SemanticType,
    ShadowHandState,
    ValidationStatus,
)


_TIMESTAMP_RE = re.compile(r"\[?\b\d{1,2}:\d{2}\b\]?", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"(?<!\d)(?:\d{1,3}(?:[\s\u00a0]+\d{3})+|\d+)(?!\d)")
_TOKEN_RE = re.compile(r"[a-zа-я0-9]+", re.IGNORECASE)


def normalize_ocr_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("ё", "е")
    text = re.sub(r"[-_/|@®©#*+\[\](){},.!?:;'\"\\]+", " ", text)
    return " ".join(_TOKEN_RE.findall(text))


def extract_amount(value: str) -> int | None:
    without_timestamp = _TIMESTAMP_RE.sub(" ", str(value or ""))
    candidates: list[tuple[int, int]] = []
    for match in _AMOUNT_RE.finditer(without_timestamp):
        digits = re.sub(r"\D", "", match.group(0))
        if not digits:
            continue
        candidates.append((len(digits), int(digits)))
    if not candidates:
        return None
    # Spaced chip amounts carry more digits than incidental card/UI fragments;
    # on ties the last amount is normally the semantic payload.
    max_digits = max(length for length, _ in candidates)
    return [amount for length, amount in candidates if length == max_digits][-1]


@dataclass(frozen=True)
class PhraseFamily:
    semantic_type: SemanticType
    category: str
    anchor_groups: tuple[tuple[str, ...], ...]
    actor_required: bool = False
    amount_required: bool = False


@dataclass(frozen=True)
class LexiconContext:
    hand_state: ShadowHandState = ShadowHandState.HAND_INIT
    street: str = "preflop"
    current_target: int = 0
    pending_responders: tuple[str, ...] = ()
    actor_can_act: bool | None = None
    result_possible: bool | None = None
    aggression_possible: bool | None = None


@dataclass(frozen=True)
class LexiconMatch:
    raw_ocr: str
    reconstructed_row: str
    actor: str | None
    actor_confidence: float
    amount: int | None
    candidates: tuple[SemanticCandidate, ...]
    status: ValidationStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_ocr": self.raw_ocr,
            "reconstructed_row": self.reconstructed_row,
            "actor": self.actor,
            "actor_confidence": round(float(self.actor_confidence), 6),
            "amount": self.amount,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "status": self.status.value,
        }


# Variants are semantic anchors, not exhaustive full-line templates.  The
# mojibake-looking Latin forms are repeatedly observed PokerDom OCR families.
POKERDOM_PHRASE_FAMILIES: tuple[PhraseFamily, ...] = (
    PhraseFamily(SemanticType.ANTE, "forced_bet", (("ставит анте", "ctasut ante", "crasut ante"),), True, True),
    PhraseFamily(
        SemanticType.SMALL_BLIND,
        "forced_bet",
        (("ставит малый блайнд", "ctasut manbiii 6naiina", "crasut manbii 6naling"),),
        True,
        True,
    ),
    PhraseFamily(
        SemanticType.BIG_BLIND,
        "forced_bet",
        (("ставит большой блайнд", "ctasut 6onbwoi 6naiina", "crasut gonbwoi 6naiing"),),
        True,
        True,
    ),
    PhraseFamily(SemanticType.FOLD, "player_action", (("сбрасывает", "c6pacbisaet", "cepacbigaet"),), True),
    PhraseFamily(SemanticType.CHECK, "player_action", (("делает чек", "чек", "genaet vek"),), True),
    PhraseFamily(SemanticType.CALL, "player_action", (("уравнивает", "ypasnuvaet", "ypasunbaet"),), True, True),
    PhraseFamily(SemanticType.BET, "player_action", (("ставит", "ctasut", "crasut"),), True, True),
    PhraseFamily(
        SemanticType.RAISE_TO,
        "player_action",
        (("повышает до", "povyshaet do", "nosbiwaet go", "noppiwaet go", "noebwaer go"),),
        True,
        True,
    ),
    PhraseFamily(
        SemanticType.RAISE_TO_ALL_IN,
        "player_action",
        (
            ("повышает до", "povyshaet do", "nosbiwaet go", "noppiwaet go", "noebwaer go"),
            ("идет ва банк", "idet va bank", "uger ba 6ahk", "ungert ba 6ahk", "uaert ba 6ahk"),
        ),
        True,
        True,
    ),
    PhraseFamily(SemanticType.HOLE_CARDS_DEALT, "deal", (("раздаются карты", "pasgayutca kapты"),)),
    PhraseFamily(SemanticType.HERO_CARDS, "deal", (("ваши карты", "bawu kapты"),)),
    PhraseFamily(SemanticType.FLOP, "street", (("раздается флоп", "pasnaetca onon", "pasnaerca onon"),)),
    PhraseFamily(SemanticType.TURN, "street", (("раздается терн", "pasnaetca tepu", "pasnaetca teepx"),)),
    PhraseFamily(SemanticType.RIVER, "street", (("раздается ривер", "pasnaetca pusep"),)),
    PhraseFamily(SemanticType.SHOWS_COMBINATION, "showdown", (("показывает комбинацию",),), True),
    PhraseFamily(SemanticType.MUCKS_HAND, "showdown", (("не показывает карты", "he nokasbibaer kaptbl"),), True),
    PhraseFamily(SemanticType.SHOWS_HAND, "showdown", (("показывает", "nokasbigaet", "noka3bibaet"),), True),
    PhraseFamily(
        SemanticType.UNCALLED_RETURN,
        "money_result",
        (("получает обратно неуравненную ставку", "nonyyaet o6patno hey pabhehhyto ctadaky"),),
        True,
        True,
    ),
    PhraseFamily(
        SemanticType.MAIN_POT_PAYOUT,
        "money_result",
        (("выигрывает", "выиграл"), ("из главного банка", "главного банка")),
        True,
        True,
    ),
    PhraseFamily(SemanticType.HAND_ID, "boundary", (("рука",), ("номер", "hand"))),
    PhraseFamily(SemanticType.HAND_FINISHED, "boundary", (("рука окончена", "hand finished"),)),
    PhraseFamily(SemanticType.NEW_HAND, "boundary", (("начинается новая рука", "new hand"),)),
    PhraseFamily(SemanticType.BOUNTY_AWARD, "tournament", (("получает награду",), ("за выбитых игроков",))),
    PhraseFamily(SemanticType.TOURNAMENT_ELIMINATION, "tournament", (("завершает участие в турнире",),), True),
    PhraseFamily(SemanticType.PLAYER_LEAVES_TABLE, "tournament", (("покидает стол",),), True),
    PhraseFamily(SemanticType.REBUY, "tournament", (("делает ребай",), ("получает", "фишек")), True, True),
    PhraseFamily(SemanticType.TIMEBANK, "service", (("использует резерв времени", "time bank"),), True),
    PhraseFamily(SemanticType.RECONNECT_WAIT, "service", (("ожидаем пока",), ("восстанавливает связь",)), True),
    PhraseFamily(SemanticType.PLAYER_INACTIVE, "service", (("вне игры",),), True),
    PhraseFamily(SemanticType.PLAYER_ACTIVE_AGAIN, "service", (("снова в игре",),), True),
    PhraseFamily(SemanticType.BREAK_STARTED, "service", (("перерыв начался",),)),
)


def _sequence_score(phrase: str, text: str) -> float:
    phrase_norm = normalize_ocr_text(phrase)
    if not phrase_norm or not text:
        return 0.0
    if phrase_norm in text:
        return 1.0
    phrase_tokens = phrase_norm.split()
    text_tokens = text.split()
    if not text_tokens:
        return 0.0
    token_scores = [
        max(SequenceMatcher(a=token, b=observed).ratio() for observed in text_tokens)
        for token in phrase_tokens
    ]
    token_score = sum(token_scores) / len(token_scores)
    window_score = 0.0
    for size in {max(1, len(phrase_tokens) - 1), len(phrase_tokens), len(phrase_tokens) + 1}:
        for start in range(0, max(0, len(text_tokens) - size + 1)):
            window = " ".join(text_tokens[start : start + size])
            window_score = max(window_score, SequenceMatcher(a=phrase_norm, b=window).ratio())
    return min(1.0, max(window_score, token_score * 0.94))


def _family_lexical_score(family: PhraseFamily, normalized: str) -> tuple[float, list[str]]:
    group_scores: list[float] = []
    evidence: list[str] = []
    for group in family.anchor_groups:
        scored = [(_sequence_score(variant, normalized), variant) for variant in group]
        best_score, best_variant = max(scored, key=lambda row: row[0])
        group_scores.append(best_score)
        evidence.append(f"anchor:{best_variant}:{best_score:.3f}")
    if not group_scores:
        return 0.0, []
    # Every semantic anchor group matters.  A missing all-in/result suffix must
    # not be hidden by a very strong generic action prefix.
    score = min(group_scores) * 0.72 + (sum(group_scores) / len(group_scores)) * 0.28
    return min(1.0, score), evidence


def _resolve_actor(text: str, roster: Sequence[str]) -> tuple[str | None, float]:
    normalized = normalize_ocr_text(text)
    exact: list[tuple[int, str]] = []
    for actor in roster:
        actor_text = str(actor or "").strip()
        actor_norm = normalize_ocr_text(actor_text)
        if actor_norm and re.search(rf"\b{re.escape(actor_norm)}\b", normalized):
            exact.append((len(actor_norm), actor_text))
    if exact:
        return max(exact)[1], 1.0

    tokens = normalized.split()
    scored: list[tuple[float, str]] = []
    for actor in roster:
        actor_text = str(actor or "").strip()
        actor_norm = normalize_ocr_text(actor_text)
        if not actor_norm:
            continue
        score = max(
            [SequenceMatcher(a=actor_norm, b=token).ratio() for token in tokens] or [0.0]
        )
        scored.append((score, actor_text))
    if not scored:
        return None, 0.0
    best_score, best_actor = max(scored)
    return (best_actor, best_score) if best_score >= 0.76 else (None, best_score)


def _context_score(
    semantic_type: SemanticType,
    context: LexiconContext,
    *,
    all_in_signal: bool,
) -> tuple[float, list[str]]:
    score = 0.55
    evidence: list[str] = []
    betting_state = context.hand_state in {
        ShadowHandState.HAND_INIT,
        ShadowHandState.PREFLOP,
        ShadowHandState.FLOP,
        ShadowHandState.TURN,
        ShadowHandState.RIVER,
    }
    if semantic_type in ACTION_TYPES:
        if betting_state:
            score += 0.20
            evidence.append("context:betting_state")
        else:
            score -= 0.30
            evidence.append("context:outside_betting_state")
        if context.actor_can_act is True:
            score += 0.20
            evidence.append("context:actor_can_act")
        elif context.actor_can_act is False:
            score -= 0.35
            evidence.append("context:actor_cannot_act")
        if context.aggression_possible is True and semantic_type in {
            SemanticType.BET,
            SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO,
            SemanticType.RAISE_TO_ALL_IN,
        }:
            score += 0.05
            evidence.append("context:aggression_possible")
    elif semantic_type in PAYOUT_TYPES:
        possible = context.result_possible is True or context.hand_state in {
            ShadowHandState.SHOWDOWN,
            ShadowHandState.RESULT,
        }
        score += 0.35 if possible else -0.25
        evidence.append("context:result_possible" if possible else "context:result_not_reached")
    elif semantic_type is SemanticType.UNCALLED_RETURN:
        possible = context.current_target > 0 or bool(context.pending_responders)
        score += 0.30 if possible else -0.15
        evidence.append("context:aggression_tail" if possible else "context:no_aggression_tail")
    elif semantic_type in STREET_TYPES:
        score += 0.20 if context.hand_state not in {ShadowHandState.RESULT, ShadowHandState.CLOSED} else -0.30
    else:
        score += 0.10

    if all_in_signal and semantic_type is SemanticType.RAISE_TO:
        score -= 0.18
        evidence.append("context:all_in_suffix_favors_raise_all_in")
    if all_in_signal and semantic_type in ALL_IN_TYPES:
        score += 0.08
        evidence.append("context:all_in_suffix")
    return max(0.0, min(1.0, score)), evidence


class PokerDomLexicon:
    """Fuzzy semantic candidate generator over preserved OCR evidence."""

    families = POKERDOM_PHRASE_FAMILIES

    def classify(
        self,
        raw_ocr: str,
        *,
        reconstructed_row: str | None = None,
        roster: Iterable[str] = (),
        context: LexiconContext | None = None,
        limit: int = 6,
    ) -> LexiconMatch:
        raw = str(raw_ocr or "")
        reconstructed = str(reconstructed_row if reconstructed_row is not None else raw)
        normalized = normalize_ocr_text(f"{raw}\n{reconstructed}")
        roster_rows = tuple(str(actor) for actor in roster if str(actor).strip())
        actor, actor_confidence = _resolve_actor(f"{raw}\n{reconstructed}", roster_rows)
        amount = extract_amount(f"{raw}\n{reconstructed}")
        match_context = context or LexiconContext()

        all_in_family = next(
            family
            for family in self.families
            if family.semantic_type is SemanticType.RAISE_TO_ALL_IN
        )
        _all_in_score, _ = _family_lexical_score(
            PhraseFamily(
                SemanticType.ALL_IN,
                "player_action",
                (all_in_family.anchor_groups[-1],),
            ),
            normalized,
        )
        all_in_signal = _all_in_score >= 0.72

        candidates: list[SemanticCandidate] = []
        for family in self.families:
            lexical_score, lexical_evidence = _family_lexical_score(family, normalized)
            if family.actor_required:
                if actor is not None:
                    lexical_score = min(1.0, lexical_score + 0.03 * actor_confidence)
                    lexical_evidence.append(f"actor:roster:{actor_confidence:.3f}")
                elif roster_rows:
                    lexical_score *= 0.82
                    lexical_evidence.append("actor:roster_unresolved")
            if family.amount_required:
                if amount is not None:
                    lexical_score = min(1.0, lexical_score + 0.025)
                    lexical_evidence.append(f"amount:{amount}")
                else:
                    lexical_score *= 0.78
                    lexical_evidence.append("amount:missing")
            if lexical_score < 0.38:
                continue
            context_score, context_evidence = _context_score(
                family.semantic_type,
                match_context,
                all_in_signal=all_in_signal,
            )
            score = lexical_score * 0.82 + context_score * 0.18
            if len(family.anchor_groups) > 1:
                score = min(1.0, score + 0.012 * (len(family.anchor_groups) - 1))
            candidates.append(
                SemanticCandidate(
                    semantic_type=family.semantic_type,
                    score=score,
                    lexical_score=lexical_score,
                    context_score=context_score,
                    evidence=tuple(lexical_evidence + context_evidence),
                )
            )

        candidates.sort(
            key=lambda candidate: (candidate.score, candidate.lexical_score), reverse=True
        )
        selected = tuple(candidates[: max(1, int(limit))])
        if not selected:
            status = ValidationStatus.UNRESOLVED
        elif selected[0].score >= 0.82:
            status = ValidationStatus.SUPPORTED
        elif selected[0].score >= 0.60:
            status = ValidationStatus.WEAK
        else:
            status = ValidationStatus.UNRESOLVED
        return LexiconMatch(
            raw_ocr=raw,
            reconstructed_row=reconstructed,
            actor=actor,
            actor_confidence=actor_confidence,
            amount=amount,
            candidates=selected,
            status=status,
        )


__all__ = [
    "LexiconContext",
    "LexiconMatch",
    "POKERDOM_PHRASE_FAMILIES",
    "PhraseFamily",
    "PokerDomLexicon",
    "extract_amount",
    "normalize_ocr_text",
]
