"""Additional last/first-mention floor, including records with missing evidence."""
import re
from statistics import mean

from track8a_design import match, prose_records, regex_observation, verify


def mention_prediction(row, index=-1):
    def extract(e):
        if regex_observation(e, index) == "?":
            return "?"
        names = e["names"]
        mention = re.findall("|".join(names), e["prose"])[index]
        return "LR"[names.index(mention)]
    return match("".join(map(extract, row["entries"])), row["signatures"])


def gate():
    scores = verify()["regex_macro"]
    for k in [0, -1]:
        scores[f"mention_{k}"] = mean(mention_prediction(r, k) == r["gold"] for r in prose_records())
    if max(scores.values()) > .60:
        raise ValueError("Regex kill")
    return scores


if __name__ == "__main__":
    print(gate())
