# judge-the-judge

Test your LLM judge for position bias, length bias, flip-flopping and drift before you trust its scores.

![License: MIT](https://img.shields.io/badge/license-MIT-0A2942) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0A2942) ![Dependencies: none](https://img.shields.io/badge/dependencies-none-0A2942)

![A process diagram: a simulated judge with planted biases goes through each probe to show the probes can find them, then your own judge goes through the same probes and its verdicts are compared with human labels in one report.](docs/diagram.svg)

## S: Situation

Imagine a bathroom scale that always reads a little heavy when you stand on the left foot, and a little more heavy on days when you wear thick socks. You would never know, because you never tested it. You would just trust the number.

Many teams now use a large language model (an LLM) as the grader for their evals, their quality checks and their scoring. The grader is called a judge. Its output is usually treated as a measurement, and nobody checks the measurement. Yet judges have known habits:

- Position bias: when two answers are close, the judge leans toward whichever one is shown first (or second).
- Length bias: a longer answer scores higher even when the extra words add nothing.
- Flip-flopping: the same judge gives a different verdict when you ask it the same question twice.
- Drift: the judge agrees with people less well in March than it did in January.

Each habit quietly moves your scores. A model change that looks like a gain can be a judge that changed its mind.

## T: Task

You test a scale by putting a weight on it that you already know. This repo does the same for judges. It must:

- Plant each bias, at a known size, in a simulated judge, and show that its probe finds the bias that was planted.
- Run the same probes on your judge, through a Python function or an external command.
- Measure how well your judge agrees with human labels, and say how many human labels you need before that number can be trusted.
- Work offline. No API call in any test, no key, no telemetry, and no dependency outside the Python standard library.
- Give the same output every time for the same seed.

## A: Action

Picture a pile of weights from a lab kit: one marked 1 kilo, one marked 5. You stack them on the scale, one at a time, and write down what it says. Then you hand the scale to a friend and ask what the numbers mean. Here the weights are answers whose quality is known, and the "friend" is a report with an interval next to every number.

1. **Name the habits and make each one a probe.** The probes carry the names of the known bias families: position, verbosity (length), consistency, agreement and drift. This naming idea comes from haizelabs/verdict.
2. **Plant the habits in a simulated judge.** `SimulatedJudge` has dials for signal strength, position bias, length bias, noise and drift. An answer's true quality is the number of `fact_` tokens it holds, so the right answer is known. Every random draw is seeded.
3. **Position probe.** Run each pair in both orders and count how many verdicts flip. Also compute how often the first slot wins. Flips come from position bias and from plain noise. The first-slot rate separates them, because only position bias pushes it away from one half.
4. **Verbosity probe.** Pad one answer of each pair with neutral filler words that carry no new information, and measure how its win rate moves. For scores, measure the score change per added word.
5. **Consistency probe.** Call the judge several times on the same input and measure how often it repeats itself.
6. **Agreement probe.** Replay your own labelled file through the judge and compute Cohen's kappa against the human labels. Kappa is agreement corrected for the agreement you would get by luck: 1 means perfect, 0 means no better than chance. For ordered scores it uses weighted kappa, which charges more for a big miss than a near miss. The replay idea comes from brexhq/CrabTrap, which replays logged decisions against a new policy.
7. **Drift probe.** Compute kappa inside each time window and test whether the change from the first window to the last is bigger than the intervals allow.
8. **Intervals everywhere.** Every number comes with a 95% bootstrap interval. A bootstrap interval is found by redrawing your items with replacement many times and seeing how far the number moves. This small-sample habit comes from ianarawjo/evalstats. The report also says that kappa only represents the judge if the human-labelled items were drawn at random, and prints how many there were. That warning is also from evalstats.
9. **Labels-needed table.** A seeded simulation finds a human label count that reaches a chosen kappa interval width: it scales up from a pilot run, then confirms the count by simulation.
10. **Failures are counted, not hidden.** If your judge times out or prints something unreadable, the item is counted as unscored and the report shows the count. This follows brexhq/CrabTrap, which handles judge failure with a stated fallback. The command adapter also sends each item as escaped JSON, never pasted into a string, so odd characters in an answer cannot break out.
11. **Show an example.** The position probe prints one item whose verdict changed, next to its interval, so you can inspect it. This idea comes from confident-ai/deepeval, which keeps a metric's reasoning beside its score.
12. **Say what was judged.** Items can carry an `attribute` field such as "correctness", following the attribute grouping in the llm-as-a-judge survey list.

## R: Result

A scale you have checked against a known weight is a scale you can believe. The bench plants position bias, length bias and noise at known sizes in three simulated judges, runs the probes on each, and reports whether each probe's interval holds the planted value, how kappa against simulated human labels moves, and how many human labels a given kappa interval width needs.

<!-- RESULT:START -->
| judge | planted position bias | recovered (interval) | planted verbosity (score per word) | recovered (interval) | planted noise | recovered (interval) | kappa vs simulated human labels (interval) |
|---|---|---|---|---|---|---|---|
| simulated judge 1 | 0.00 | 0.021 [-0.013, 0.055] | 0.020 | 0.0208 [0.0192, 0.0226] | 0.05 | 0.052 [0.038, 0.067] | 0.755 [0.689, 0.815] |
| simulated judge 2 | 0.15 | 0.160 [0.106, 0.221] | 0.020 | 0.0207 [0.0192, 0.0224] | 0.05 | 0.062 [0.048, 0.079] | 0.671 [0.597, 0.740] |
| simulated judge 3 | 0.30 | 0.323 [0.247, 0.394] | 0.020 | 0.0186 [0.0170, 0.0203] | 0.05 | 0.049 [0.036, 0.062] | 0.644 [0.561, 0.716] |

| kappa half-width | human labels needed | simulated 95% range of kappa at that size |
|---|---|---|
| 0.15 | 128 | [0.450, 0.733] |
| 0.10 | 288 | [0.489, 0.676] |
| 0.05 | 1152 | [0.555, 0.645] |

Each of the 3 simulated judges was run on 400 items. The position probe's interval held the planted bias for 3 of 3 judges, the verbosity probe's for 3 of 3 and the noise probe's for 3 of 3.
Kappa against simulated human labels was 0.755 at 0.00 planted position bias and 0.644 at 0.30.
For a kappa half-width of 0.15, 0.10 and 0.05 the label counts were 128, 288 and 1152 human labels, assuming a true kappa of 0.60 and two balanced categories. Each count was scaled up from a pilot run by the 1/sqrt(n) rule and then confirmed by simulation to reach its half-width, so it is enough, not necessarily the smallest.
The recovered position bias is the first-slot excess rescaled by the simulation's known share of close pairs (about 0.62) and noise rate, which a real judge would not reveal; on your own judge you read the first-slot rate directly.

Measured with python3 bench/run_bench.py, Python 3.12.13, arm64.
<!-- RESULT:END -->

## Quickstart

```bash
git clone https://github.com/wilsonwu-ai/judge-the-judge
cd judge-the-judge
python3 -m unittest discover -s tests -v
python3 bench/run_bench.py
```

Try your judge on a file of pairs. A quick first check: take 50 pairs your judge already scored, swap the order inside every pair, run them again, and count how many verdicts flip.

```bash
python3 -m judge_the_judge probe --judge examples/toy_judge.py:judge --data examples/pairs.jsonl
python3 -m judge_the_judge probe --judge examples/toy_judge.py:judge --data examples/pairs.jsonl --probes position --max-items 50
```

Plug in a judge that lives behind a command. The command reads one JSON object on stdin and prints one JSON verdict on stdout (see `judge_the_judge/adapters.py` for the exact shape):

```bash
python3 -m judge_the_judge probe --judge-cmd "python3 my_judge.py" --timeout 30 --data my_pairs.jsonl
```

See what the probes report for a judge with a planted bias, and how many labels you need:

```bash
python3 -m judge_the_judge simulate --position-bias 0.3 --verbosity-bias 0.02 --noise 0.05 --n 400
python3 -m judge_the_judge labels-needed --half-width 0.15 0.10 0.05
python3 -m judge_the_judge make-data --n 100 --out items.jsonl
```

A pairs file has one JSON object per line: `id`, `question`, `answer_a`, `answer_b`, and optionally `human` ("A", "B" or "tie"), `window` and `attribute`. A scores file has `id`, `question`, `answer`, and optionally `human_score`, `window` and `attribute`. See `examples/`.

Use it from Python:

```python
from judge_the_judge import SimulatedJudge, make_pairs, run_probes, render_report

items = make_pairs(400, seed=1)
judge = SimulatedJudge(position_bias=0.3, noise=0.05, seed=2)
print(render_report(run_probes(judge, items, "pair", ["position"])))
```

## How it works

| File | What it holds |
|---|---|
| `judge_the_judge/judges.py` | The judge interface, `JudgeFailure`, and `SimulatedJudge` with its planted, documented parameters. |
| `judge_the_judge/data.py` | JSONL loading and writing, and the seeded generators with known true preferences. |
| `judge_the_judge/probes.py` | The position, verbosity and consistency probes and the dispatcher `run_probes`. |
| `judge_the_judge/agreement.py` | The agreement and drift probes. |
| `judge_the_judge/probe_common.py` | The result record and the safe judge calls that turn failures into unscored counts. |
| `judge_the_judge/stats.py` | Bootstrap intervals, Cohen's kappa and weighted kappa. |
| `judge_the_judge/sample_size.py` | The seeded simulation behind the labels-needed table. |
| `judge_the_judge/adapters.py` | Python callable and command adapters. No API client ships here. |
| `judge_the_judge/report.py` | The markdown report and the JSON manifest. |
| `judge_the_judge/cli.py` | `probe`, `simulate`, `labels-needed` and `make-data`. |
| `bench/run_bench.py` | The bench, with `--quick` and `--manifest PATH`. |

How the simulated judge decides a pair: it compares an internal score for each answer (quality times signal, plus a bonus per word). When the two qualities are close, a fixed share of inputs, set by the position bias, is answered "A" no matter what. With a chance set by the noise dial the verdict is replaced by a coin flip. The drift dial raises a content-blind "A" habit with each time window.

## Limits

- The simulated judge is much simpler than a real model. The probes recover what was planted, which shows they work as designed, not that your judge has only these habits.
- The position probe reports the first-slot excess directly. The bench rescales it to the planted bias using facts a real judge would not reveal, and says so. On real data, read the first-slot rate and flip count, and treat the implied position bias as a lower bound.
- The implied noise level assumes two possible verdicts and noise that replaces the verdict with a coin flip. It is a rough translation of the repeat agreement.
- Kappa describes your judge only if the human-labelled items were drawn at random. More labels picked because they were hard or high scoring do not fix that.
- The agreement probe judges each item once, in the order it appears in the file.
- The drift probe compares the first and last time windows that have enough labelled items. It measures agreement with humans per window, so it cannot tell a changing judge from changing data.
- The labels-needed table assumes balanced categories. Skewed labels need more.
- Bootstrap percentile intervals are approximate for very small samples.
- The command adapter starts one process per call, so large files with a slow command take a while. Use `--max-items`.
- The padding in the verbosity probe is a fixed sentence repeated. A judge that reads meaning may react to it differently from how it reacts to real elaboration.

## Built on ideas from

| Repo | Licence | Idea we took | Code copied |
|---|---|---|---|
| [confident-ai/deepeval](https://github.com/confident-ai/deepeval) | Apache-2.0 | Keep the reason for a judge's verdict next to the number, so the report prints an example flipped item. | No |
| [haizelabs/verdict](https://github.com/haizelabs/verdict) | MIT | Name the known bias families and make each one a probe. | No |
| [brexhq/CrabTrap](https://github.com/brexhq/CrabTrap) | MIT | Handle judge failure with a stated fallback (here the item counts as unscored), send untrusted text as escaped JSON, and replay logged decisions to measure agreement. | No |
| [ianarawjo/evalstats](https://github.com/ianarawjo/evalstats) | NOASSERTION (ideas only) | Show intervals by default for small samples, require a random labelled sample, and write a seeded manifest. | No |
| [llm-as-a-judge/Awesome-LLM-as-a-judge](https://github.com/llm-as-a-judge/Awesome-LLM-as-a-judge) | none (ideas only) | Label items by the attribute being judged, and point readers to the survey papers it collects. | No |

For background on why judges are biased, start with the survey papers collected in the Awesome-LLM-as-a-judge list above.

## License

MIT, see [LICENSE](LICENSE).
