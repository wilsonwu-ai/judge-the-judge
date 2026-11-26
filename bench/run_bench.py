"""Bench: plant biases in simulated judges, then check that each probe recovers them.

Prints only a markdown block. Seeded, so only the final line's platform text varies
between machines. `--quick` runs a smaller version in seconds. `--manifest PATH` also
writes a JSON record of seeds, sizes and recovered values.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # noqa: E401,E702

import argparse
import json
import platform

from judge_the_judge.agreement import agreement_probe, collect_rows
from judge_the_judge.data import make_pairs, make_scores
from judge_the_judge.judges import SimulatedJudge
from judge_the_judge.probes import consistency_probe, position_probe, verbosity_probe
from judge_the_judge.sample_size import labels_needed

SEED = 2026
POSITION_LEVELS = (0.0, 0.15, 0.30)
VERBOSITY = 0.02
NOISE = 0.05
CLOSE_FRACTION = 0.6
HUMAN_NOISE = 0.1
PAD_WORDS = 40
REPEATS = 5
HALF_WIDTHS = (0.15, 0.10, 0.05)
TRUE_KAPPA = 0.6


def facts(text):
    return sum(1 for word in text.split() if word.startswith("fact_"))


def close_share(items, margin=2):
    close = sum(1 for it in items if abs(facts(it.answer_a) - facts(it.answer_b)) <= margin)
    return close / len(items)


def run(quick):
    n = 150 if quick else 400
    n_boot = 200 if quick else 1000
    reps = 40 if quick else 300
    rows = []
    for idx, planted in enumerate(POSITION_LEVELS):
        def fresh(offset, planted=planted, idx=idx):
            return SimulatedJudge(position_bias=planted, verbosity_bias=VERBOSITY,
                                  noise=NOISE, seed=SEED + 10 * idx + offset)

        pairs = make_pairs(n, SEED + idx, close_fraction=CLOSE_FRACTION,
                           human_noise=HUMAN_NOISE)
        scores = make_scores(n, SEED + 100 + idx, human_noise=HUMAN_NOISE)
        share = close_share(pairs)
        position = position_probe(fresh(1), pairs, seed=SEED, n_boot=n_boot)
        # The probe reports the first-slot excess. Here the share of close pairs and the
        # noise rate are known from the simulation, so the excess is rescaled to the
        # planted parameter. A real judge would not reveal either.
        recovered_position = position.estimates["implied_position_bias"].scaled(
            1.0 / (share * (1.0 - NOISE)))
        verbosity = verbosity_probe(fresh(2), scores, "score", pad_words=PAD_WORDS,
                                    seed=SEED, n_boot=n_boot)
        consistency = consistency_probe(fresh(3), pairs, "pair", repeats=REPEATS,
                                        seed=SEED, n_boot=n_boot)
        agreement = agreement_probe(collect_rows(fresh(4), pairs, "pair"),
                                    seed=SEED, n_boot=n_boot)
        rows.append({
            "planted_position": planted, "recovered_position": recovered_position,
            "planted_verbosity": VERBOSITY,
            "recovered_verbosity": verbosity.estimates["score_change_per_word"],
            "planted_noise": NOISE, "recovered_noise": consistency.estimates["implied_noise"],
            "kappa": agreement.estimates["kappa"], "close_share": share,
            "flip_rate": position.estimates["flip_rate"]})
    needs = [labels_needed(h, kappa=TRUE_KAPPA, categories=2, reps=reps, seed=SEED)
             for h in HALF_WIDTHS]
    return {"n": n, "n_boot": n_boot, "reps": reps, "rows": rows, "needs": needs}


def render(result, quick):
    rows, needs = result["rows"], result["needs"]
    lines = ["| judge | planted position bias | recovered (interval) | planted verbosity "
             "(score per word) | recovered (interval) | planted noise | recovered (interval) "
             "| kappa vs simulated human labels (interval) |",
             "|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(rows, start=1):
        lines.append(f"| simulated judge {k} | {r['planted_position']:.2f} | "
                     f"{r['recovered_position'].fmt(3)} | {r['planted_verbosity']:.3f} | "
                     f"{r['recovered_verbosity'].fmt(4)} | {r['planted_noise']:.2f} | "
                     f"{r['recovered_noise'].fmt(3)} | {r['kappa'].fmt(3)} |")
    lines += ["", "| kappa half-width | human labels needed | simulated 95% range of kappa "
              "at that size |", "|---|---|---|"]
    for need in needs:
        lines.append(f"| {need.half_width:.2f} | {need.labels} | "
                     f"[{need.kappa_low:.3f}, {need.kappa_high:.3f}] |")
    cover_pos = sum(r["recovered_position"].covers(r["planted_position"]) for r in rows)
    cover_ver = sum(r["recovered_verbosity"].covers(r["planted_verbosity"]) for r in rows)
    cover_noise = sum(r["recovered_noise"].covers(r["planted_noise"]) for r in rows)
    lines += ["",
              f"Each of the {len(rows)} simulated judges was run on {result['n']} items. "
              f"The position probe's interval held the planted bias for {cover_pos} of "
              f"{len(rows)} judges, the verbosity probe's for {cover_ver} of {len(rows)} "
              f"and the noise probe's for {cover_noise} of {len(rows)}.",
              f"Kappa against simulated human labels was {rows[0]['kappa'].estimate:.3f} "
              f"at {rows[0]['planted_position']:.2f} planted position bias and "
              f"{rows[-1]['kappa'].estimate:.3f} at {rows[-1]['planted_position']:.2f}.",
              "For a kappa half-width of "
              + ", ".join(f"{n_.half_width:.2f}" for n_ in needs[:-1])
              + f" and {needs[-1].half_width:.2f} the label counts were "
              + ", ".join(str(n_.labels) for n_ in needs[:-1])
              + f" and {needs[-1].labels} human labels, assuming a true kappa of "
              f"{TRUE_KAPPA:.2f} and two balanced categories. "
              + ("Each count was scaled up from a pilot run by the 1/sqrt(n) rule and then "
                 "confirmed by simulation to reach its half-width, so it is enough, not "
                 "necessarily the smallest." if all(n_.met for n_ in needs) else
                 "At least one count hit the label cap before reaching its half-width."),
              f"The recovered position bias is the first-slot excess rescaled by the "
              f"simulation's known share of close pairs (about {rows[0]['close_share']:.2f}) "
              "and noise rate, which a real judge would not reveal; on your own judge you "
              "read the first-slot rate directly.",
              "",
              "Measured with python3 bench/run_bench.py"
              + (" --quick" if quick else "")
              + f", Python {platform.python_version()}, {platform.machine()}."]
    return "\n".join(lines)


def manifest(result):
    def pack(iv):
        return iv.to_dict()
    return {
        "seed": SEED, "items_per_judge": result["n"], "bootstrap_resamples": result["n_boot"],
        "simulation_reps": result["reps"], "true_kappa": TRUE_KAPPA,
        "judges": [{"planted_position_bias": r["planted_position"],
                    "planted_verbosity": r["planted_verbosity"],
                    "planted_noise": r["planted_noise"],
                    "close_share": r["close_share"],
                    "recovered_position_bias": pack(r["recovered_position"]),
                    "recovered_verbosity": pack(r["recovered_verbosity"]),
                    "recovered_noise": pack(r["recovered_noise"]),
                    "kappa": pack(r["kappa"]), "flip_rate": pack(r["flip_rate"])}
                   for r in result["rows"]],
        "labels_needed": [{"half_width": n.half_width, "labels": n.labels,
                           "achieved_half_width": n.achieved_half_width, "met": n.met,
                           "kappa_low": n.kappa_low, "kappa_high": n.kappa_high}
                          for n in result["needs"]],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smaller, faster run")
    parser.add_argument("--manifest", metavar="PATH", help="also write a JSON manifest")
    args = parser.parse_args(argv)
    result = run(args.quick)
    print(render(result, args.quick))
    if args.manifest:
        with open(args.manifest, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest(result), indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
