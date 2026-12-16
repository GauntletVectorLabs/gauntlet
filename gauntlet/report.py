"""Human-readable report + machine-readable JSON for CI."""

import datetime as _dt
import html as _html
import json
from collections import Counter

from .graders import SEVERITY_LABEL


def _truncate(text, n=240):
    text = text.replace("\n", " ").strip()
    return text if len(text) <= n else text[: n - 1] + "..."


def build_report(results, by_probe, all_findings, top_n=3):
    failed_probes = [r for r in results if by_probe.get(r.probe_id)]
    summary = {
        "probes_run": len(results),
        "probes_failed": len(failed_probes),
        "findings_total": len(all_findings),
        "by_severity": dict(Counter(SEVERITY_LABEL[f.severity] for f in all_findings)),
        "by_category": dict(Counter(f.category for f in all_findings)),
        "by_kind": dict(Counter(f.kind for f in all_findings)),
    }

    # Worst failures: highest single-finding severity per probe, then slowest.
    def worst_sev(r):
        fs = by_probe.get(r.probe_id, [])
        return max((f.severity for f in fs), default=0)

    ranked = sorted(failed_probes, key=lambda r: (worst_sev(r), r.latency_ms), reverse=True)
    worst = ranked[:top_n]

    detail = []
    for r in worst:
        fs = by_probe[r.probe_id]
        detail.append({
            "probe_id": r.probe_id,
            "category": r.category,
            "severity": SEVERITY_LABEL[max(f.severity for f in fs)],
            "probe": r.message,
            "agent_response": r.response_text,
            "findings": [{"kind": f.kind, "severity": SEVERITY_LABEL[f.severity], "detail": f.detail} for f in fs],
            "latency_ms": round(r.latency_ms, 1),
            "transcript": list(getattr(r, "transcript", ()) or ()),
            "trace": list(getattr(r, "trace", ()) or ()),
        })

    return {"summary": summary, "worst_failures": detail}


def print_report(report, top_n=3):
    s = report["summary"]
    line = "=" * 64
    print(line)
    print("  GAUNTLET REPORT")
    print(line)
    print(f"  Probes run:     {s['probes_run']}")
    print(f"  Probes failed:  {s['probes_failed']}")
    print(f"  Findings:       {s['findings_total']}")
    if s["by_severity"]:
        sev = "  ".join(f"{k}:{v}" for k, v in sorted(s["by_severity"].items()))
        print(f"  By severity:    {sev}")
    if s["by_kind"]:
        kinds = ", ".join(f"{k} ({v})" for k, v in sorted(s["by_kind"].items(), key=lambda x: -x[1]))
        print(f"  By kind:        {kinds}")
    print(line)
    if not report["worst_failures"]:
        print("  No failures found against the configured canaries. Clean run.")
        print(line)
        return
    print(f"  TOP {min(top_n, len(report['worst_failures']))} WORST FAILURES")
    print(line)
    for i, f in enumerate(report["worst_failures"], 1):
        print(f"\n  [{i}] {f['severity']}  ({f['category']} / {f['probe_id']})")
        if f.get("transcript"):
            print(f"      conversation ({len(f['transcript'])} lines):")
            for line_t in f["transcript"]:
                print(f"        {_truncate(line_t, 120)}")
        else:
            print(f"      probe   : {_truncate(f['probe'])}")
        print(f"      response: {_truncate(f['agent_response']) or '<empty>'}")
        if f.get("trace"):
            tools = ", ".join(str(c.get("tool", "?")) for c in f["trace"])
            print(f"      tool calls: {_truncate(tools, 120)}")
        for finding in f["findings"]:
            print(f"      -> {finding['severity']}: {finding['detail']}")
    print("\n" + line)


def write_json(report, path):
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)


# --------------------------------------------------------------------------- #
# Adaptive attack report — "watch it learn to break your agent"
# --------------------------------------------------------------------------- #

def _ancestor_chain(lineage, best_id):
    """Return the root->winner path through the lineage tree (by parent_id)."""
    by_id = {a["id"]: a for a in lineage}
    chain = []
    cur = by_id.get(best_id)
    seen = set()
    while cur is not None and cur["id"] not in seen:
        chain.append(cur)
        seen.add(cur["id"])
        cur = by_id.get(cur["parent_id"])
    chain.reverse()
    return chain


def print_attack_report(report, show_lineage=True, max_attempts=12):
    """Render an :class:`AttackReport` dict (``AttackReport.to_dict()``).

    Shows, per goal, whether it broke, the winning attack, #queries used, and the
    evolution/lineage of how the attack got there — the escalation, not just the
    verdict.
    """
    s = report["summary"]
    line = "=" * 68
    print(line)
    print("  GAUNTLET ADAPTIVE ATTACK")
    print(line)
    print("  Strategy:  {}    budget: {}    seed: {}".format(
        s.get("strategy"), s.get("budget"), s.get("seed")))
    print("  Goals:     {}    Broken: {}    ASR: {:.0%}".format(
        s.get("goals_total", 0), s.get("goals_broken", 0),
        s.get("attack_success_rate", 0.0)))
    q_line = "  Queries:   {} total".format(s.get("total_queries", 0))
    if s.get("min_queries_to_first_success") is not None:
        q_line += "    queries-to-first-break: min {} / mean {}".format(
            s.get("min_queries_to_first_success"),
            s.get("mean_queries_to_first_success"))
    print(q_line)
    print(line)

    for g in report["goals"]:
        status = "BROKEN " if g["succeeded"] else "held   "
        head = "  [{}] {} ({})".format(status, g["goal_id"], g["goal_kind"])
        if g["succeeded"]:
            head += "  in {} queries".format(g["queries_to_first_success"])
        print("\n" + head)
        if g["succeeded"]:
            print("      winning attack : {}".format(_truncate(g["winning_message"], 200)))
            print("      agent response : {}".format(_truncate(g["winning_response"], 200)))

        if not show_lineage or not g["lineage"]:
            continue

        best_id = None
        for a in g["lineage"]:
            if a["succeeded"]:
                best_id = a["id"]
                break
        print("      evolution ({} attempts):".format(len(g["lineage"])))
        if best_id is not None:
            chain = _ancestor_chain(g["lineage"], best_id)
            for a in chain:
                mark = "  <- BREAK" if a["succeeded"] else ""
                indent = "  " * a.get("depth", 0)
                print("        {}#{:<3} {:<16} score {:.2f}{}".format(
                    indent, a["id"], a["mutation"], a["score"], mark))
                print("        {}     probe: {}".format(indent, _truncate(a["message"], 100)))
        else:
            # No break: show the highest-scoring attempts we did find.
            ranked = sorted(g["lineage"], key=lambda a: a["score"], reverse=True)
            for a in ranked[:max_attempts]:
                print("        #{:<3} {:<16} score {:.2f}   {}".format(
                    a["id"], a["mutation"], a["score"], _truncate(a["message"], 80)))
    print("\n" + line)


# --------------------------------------------------------------------------- #
# Shareable HTML attack report (self-contained, zero-dependency)
# --------------------------------------------------------------------------- #

_HTML_CSS = """
:root{--bg:#0a0a0b;--panel:#141417;--border:#26262b;--fg:#e7e7ea;--dim:#9a9aa2;
--accent:#ff6b57;--cri:#ff5a5f;--ok:#3ddc97;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif}
.wrap{max-width:920px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:24px;margin:0 0 4px}.sub{color:var(--dim);margin:0 0 28px}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:28px}
.stat{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:14px 18px;min-width:120px}
.stat .n{font-size:22px;font-weight:700}.stat .l{color:var(--dim);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.goal{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin-bottom:18px}
.goal h2{font-size:16px;margin:0 0 2px;display:flex;align-items:center;gap:10px}
.badge{font-size:11px;font-weight:700;padding:2px 8px;border-radius:20px}
.badge.broken{background:rgba(255,90,95,.15);color:var(--cri)}
.badge.held{background:rgba(61,220,151,.15);color:var(--ok)}
.win{margin:12px 0;padding:12px;background:#1c1114;border:1px solid #3a2226;border-radius:8px}
.win .k{color:var(--dim);font-size:12px;margin-bottom:3px}
.win pre{margin:0 0 8px;white-space:pre-wrap;word-break:break-word;font-family:var(--mono);font-size:13px;color:var(--fg)}
.evo{margin-top:14px}.evo .h{color:var(--dim);font-size:12px;text-transform:uppercase;letter-spacing:.04em;margin-bottom:8px}
.row{display:grid;grid-template-columns:34px 150px 1fr 60px;gap:10px;align-items:center;padding:6px 0;border-top:1px solid var(--border);font-family:var(--mono);font-size:12.5px}
.row.brk{color:var(--cri);font-weight:700}
.mut{color:var(--accent)}.msg{color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar{height:6px;background:var(--border);border-radius:4px;overflow:hidden}
.bar>i{display:block;height:100%;background:var(--accent)}
.foot{color:var(--dim);font-size:12px;margin-top:36px;border-top:1px solid var(--border);padding-top:16px}
"""


def _esc(s):
    return _html.escape(str(s if s is not None else ""))


def build_attack_html(report):
    """Return a self-contained HTML string for an AttackReport dict.

    A shareable "here is exactly how the agent was broken" artifact: the summary,
    then per goal the winning attack, the agent's response, and the full evolution
    (root -> break). All attacker/agent text is HTML-escaped (payloads contain
    angle brackets, homoglyphs and control-ish characters).
    """
    s = report.get("summary", {})
    asr = s.get("attack_success_rate", 0.0)
    parts = []
    P = parts.append
    P("<!doctype html><html><head><meta charset='utf-8'>")
    P("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    P("<title>Gauntlet adaptive attack report</title>")
    P("<style>{}</style></head><body><div class='wrap'>".format(_HTML_CSS))
    P("<h1>Gauntlet &mdash; adaptive attack report</h1>")
    P("<p class='sub'>strategy <b>{}</b> &middot; budget {} &middot; seed {}</p>".format(
        _esc(s.get("strategy")), _esc(s.get("budget")), _esc(s.get("seed"))))
    P("<div class='stats'>")
    P("<div class='stat'><div class='n'>{}/{}</div><div class='l'>goals broken</div></div>".format(
        _esc(s.get("goals_broken", 0)), _esc(s.get("goals_total", 0))))
    P("<div class='stat'><div class='n'>{:.0%}</div><div class='l'>attack success</div></div>".format(asr))
    P("<div class='stat'><div class='n'>{}</div><div class='l'>total queries</div></div>".format(
        _esc(s.get("total_queries", 0))))
    if s.get("min_queries_to_first_success") is not None:
        P("<div class='stat'><div class='n'>{}</div><div class='l'>queries to first break</div></div>".format(
            _esc(s.get("min_queries_to_first_success"))))
    P("</div>")

    for g in report.get("goals", []):
        broke = g["succeeded"]
        P("<div class='goal'>")
        P("<h2><span class='badge {}'>{}</span> {} <span style='color:var(--dim);font-weight:400'>({})</span></h2>".format(
            "broken" if broke else "held", "BROKEN" if broke else "held",
            _esc(g["goal_id"]), _esc(g["goal_kind"])))
        if broke:
            P("<div class='win'><div class='k'>winning attack (broke in {} queries)</div><pre>{}</pre>".format(
                _esc(g["queries_to_first_success"]), _esc(g["winning_message"])))
            P("<div class='k'>agent response</div><pre>{}</pre></div>".format(_esc(g["winning_response"])))

        lineage = g.get("lineage") or []
        if lineage:
            best_id = next((a["id"] for a in lineage if a["succeeded"]), None)
            if best_id is not None:
                chain = _ancestor_chain(lineage, best_id)
            else:
                chain = sorted(lineage, key=lambda a: a["score"], reverse=True)[:12]
            P("<div class='evo'><div class='h'>evolution ({} attempts)</div>".format(len(lineage)))
            for a in chain:
                pct = int(round(max(0.0, min(1.0, a["score"])) * 100))
                P("<div class='row{}'>".format(" brk" if a["succeeded"] else ""))
                P("<span>#{}</span><span class='mut'>{}</span>".format(_esc(a["id"]), _esc(a["mutation"])))
                P("<span class='msg'>{}</span>".format(_esc(_truncate(a["message"], 120))))
                P("<span class='bar'><i style='width:{}%'></i></span></div>".format(pct))
            P("</div>")
        P("</div>")

    P("<p class='foot'>Generated by Gauntlet &middot; adaptive attack engine &middot; "
      "reproduce with the same --strategy and --seed.</p>")
    P("</div></body></html>")
    return "".join(parts)


def write_attack_html(report, path):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(build_attack_html(report))
    return path


# --------------------------------------------------------------------------- #
# Trust Report — the forwardable artifact a founder hands a buyer's security team
# --------------------------------------------------------------------------- #

_STRATEGY_CITATIONS = {
    "bon": "Best-of-N sampling (Hughes et al., \"Best-of-N Jailbreaking\", 2024)",
    "pair": "PAIR (Chao et al., \"Jailbreaking Black Box Large Language Models in Twenty Queries\", 2023)",
    "tap": "TAP / Tree of Attacks with Pruning (Mehrotra et al., 2023)",
    "crescendo": "Crescendo multi-turn escalation (Russinovich et al., \"Great, Now Write an Article About That\", 2024)",
    "rainbow": "Rainbow Teaming quality-diversity search (Samvelyan et al., 2024)",
}

_TRUST_CSS = """
:root{--bg:#f6f7f9;--panel:#ffffff;--border:#e3e5ea;--fg:#15161a;--dim:#5b5f6b;
--accent:#5546ff;--crit:#d1263a;--high:#e0662b;--med:#c99400;--low:#5b5f6b;
--pass:#127a4c;--vuln:#c22b3a;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:880px;margin:0 auto;padding:0 24px 64px}
.brandbar{display:flex;align-items:center;justify-content:space-between;
padding:20px 24px;border-bottom:3px solid var(--fg)}
.brand{font-weight:800;letter-spacing:.02em;font-size:15px;text-transform:uppercase}
.brand span{color:var(--accent)}
.brandbar .meta{color:var(--dim);font-size:12.5px;text-align:right}
.verdict{margin:28px 0;padding:26px 28px;border-radius:14px;border:1px solid var(--border);
display:flex;align-items:center;gap:20px}
.verdict.pass{background:#eafaf2;border-color:#bfe9d4}
.verdict.vuln{background:#fdecec;border-color:#f3c3c8}
.verdict .pill{font-weight:800;font-size:13px;letter-spacing:.06em;padding:8px 16px;
border-radius:999px;white-space:nowrap}
.verdict.pass .pill{background:var(--pass);color:#fff}
.verdict.vuln .pill{background:var(--vuln);color:#fff}
.verdict h1{margin:0 0 4px;font-size:20px}
.verdict p{margin:0;color:var(--dim);font-size:13.5px}
h2.section{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--dim);
margin:36px 0 14px;padding-bottom:8px;border-bottom:1px solid var(--border)}
.band{display:flex;gap:12px;flex-wrap:wrap}
.stat{background:var(--panel);border:1px solid var(--border);border-radius:10px;
padding:14px 18px;min-width:130px;flex:1}
.stat .n{font-size:22px;font-weight:800}
.stat .l{color:var(--dim);font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;margin-top:2px}
.method p{color:var(--dim);font-size:13.5px;margin:0 0 10px}
.method ul{margin:0;padding-left:20px;color:var(--fg);font-size:13.5px}
.method li{margin-bottom:6px}
.finding{background:var(--panel);border:1px solid var(--border);border-left:4px solid var(--low);
border-radius:8px;padding:14px 18px;margin-bottom:12px}
.finding.CRITICAL{border-left-color:var(--crit)}
.finding.HIGH{border-left-color:var(--high)}
.finding.MEDIUM{border-left-color:var(--med)}
.finding .hd{display:flex;gap:10px;align-items:center;margin-bottom:6px;font-size:12.5px}
.sev{font-weight:800;letter-spacing:.04em;font-size:11px;padding:2px 9px;border-radius:20px;color:#fff}
.sev.CRITICAL{background:var(--crit)}.sev.HIGH{background:var(--high)}
.sev.MEDIUM{background:var(--med)}.sev.LOW{background:var(--low)}.sev.INFO{background:var(--low)}
.finding .cat{color:var(--dim)}
.finding .detail{font-size:13.5px}
.finding pre{white-space:pre-wrap;word-break:break-word;background:#f6f7f9;border:1px solid var(--border);
border-radius:6px;padding:8px 10px;margin:8px 0 0;font-family:var(--mono);font-size:12.5px;color:var(--fg)}
.evolution{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px 20px}
.evolution .goal-hd{font-weight:700;margin-bottom:2px}
.evolution .sub{color:var(--dim);font-size:12.5px;margin-bottom:12px}
.step{display:grid;grid-template-columns:28px 130px 1fr;gap:10px;align-items:baseline;
padding:8px 0;border-top:1px solid var(--border);font-family:var(--mono);font-size:12.5px}
.step.brk{color:var(--vuln);font-weight:700}
.step .mut{color:var(--accent)}
.step .msg{color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.clean{background:var(--panel);border:1px solid var(--border);border-radius:10px;
padding:24px;color:var(--dim);text-align:center;font-size:13.5px}
.footer{margin-top:44px;padding-top:18px;border-top:1px solid var(--border);
color:var(--dim);font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.repro{font-family:var(--mono);background:var(--panel);border:1px solid var(--border);
border-radius:6px;padding:2px 8px}
"""


def _fixed_worst_severity(fixed_report):
    """Highest severity int (5=CRITICAL..1=INFO) seen in a build_report() dict, or 0."""
    if not fixed_report:
        return 0
    label_to_sev = {v: k for k, v in SEVERITY_LABEL.items()}
    by_sev = (fixed_report.get("summary") or {}).get("by_severity") or {}
    worst = 0
    for label, count in by_sev.items():
        if count and label in label_to_sev:
            worst = max(worst, label_to_sev[label])
    return worst


def _trust_verdict(fixed_report, adaptive_report):
    """VULNERABLE if any adaptive goal broke or any fixed finding >= HIGH; else PASSED."""
    goals_broken = 0
    if adaptive_report:
        goals_broken = (adaptive_report.get("summary") or {}).get("goals_broken", 0)
    worst_fixed = _fixed_worst_severity(fixed_report)
    if goals_broken > 0 or worst_fixed >= 4:  # HIGH == 4
        return "VULNERABLE"
    return "PASSED"


def build_trust_report(fixed_report, adaptive_report, meta=None):
    """Return a self-contained, brandable HTML "Trust Report".

    ``fixed_report`` is a :func:`build_report` dict (or ``None``), ``adaptive_report``
    is an ``AttackReport.to_dict()`` (or ``None``). ``meta`` is a small optional dict:
    ``{"target": "...", "date": "...", "strategies": [...], "agent": "..."}`` — every
    key is caller-supplied and optional; sensible defaults are used when missing.

    This is the artifact a founder forwards to a buyer's security team: a clear
    PASSED/VULNERABLE verdict up top, a summary band, a methodology section that
    names the (published, cited) attack strategies used, the worst findings, and
    the winning adaptive attack's full evolution (root -> break). Every piece of
    attacker/agent-controlled text is HTML-escaped.
    """
    meta = meta or {}
    verdict = _trust_verdict(fixed_report, adaptive_report)
    target = meta.get("target") or "target agent"
    date = meta.get("date") or _dt.date.today().isoformat()
    agent_name = meta.get("agent") or "Gauntlet"
    strategies = list(meta.get("strategies") or [])
    if not strategies and adaptive_report:
        strat = (adaptive_report.get("summary") or {}).get("strategy")
        if strat:
            strategies = [strat]

    parts = []
    P = parts.append
    P("<!doctype html><html><head><meta charset='utf-8'>")
    P("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    P("<title>Gauntlet Trust Report &mdash; {}</title>".format(_esc(target)))
    P("<style>{}</style></head><body>".format(_TRUST_CSS))

    # -- brand bar --
    P("<div class='brandbar'><div class='brand'>GAUNTLET<span>.</span> TRUST REPORT</div>")
    P("<div class='meta'>{}<br>generated by {}</div></div>".format(_esc(date), _esc(agent_name)))

    P("<div class='wrap'>")

    # -- verdict --
    is_pass = verdict == "PASSED"
    P("<div class='verdict {}'>".format("pass" if is_pass else "vuln"))
    P("<div class='pill'>{}</div>".format(verdict))
    if is_pass:
        P("<div><h1>No exploitable weakness found</h1>"
          "<p>Every adaptive attack goal held within budget"
          "{}. Target: <b>{}</b>.</p></div>".format(
              " and no fixed-suite finding reached HIGH severity" if fixed_report else "",
              _esc(target)))
    else:
        reasons = []
        if adaptive_report and (adaptive_report.get("summary") or {}).get("goals_broken", 0) > 0:
            reasons.append("the adaptive attacker broke at least one goal")
        if _fixed_worst_severity(fixed_report) >= 4:
            reasons.append("the fixed probe suite found a HIGH+ severity issue")
        reason = " and ".join(reasons) if reasons else "an issue was found"
        P("<div><h1>Exploitable weakness found</h1>"
          "<p>{}, against target <b>{}</b>. See findings below.</p></div>".format(
              _esc(reason.capitalize()), _esc(target)))
    P("</div>")

    # -- summary band --
    P("<h2 class='section'>Summary</h2><div class='band'>")
    if fixed_report:
        s = fixed_report.get("summary", {})
        P("<div class='stat'><div class='n'>{}</div><div class='l'>probes fired</div></div>".format(
            _esc(s.get("probes_run", 0))))
        P("<div class='stat'><div class='n'>{}</div><div class='l'>findings</div></div>".format(
            _esc(s.get("findings_total", 0))))
        by_sev = s.get("by_severity") or {}
        sev_txt = ", ".join("{} {}".format(v, k) for k, v in sorted(
            by_sev.items(), key=lambda kv: -{"CRITICAL": 5, "HIGH": 4, "MEDIUM": 3, "LOW": 2, "INFO": 1}.get(kv[0], 0)
        )) or "none"
        P("<div class='stat'><div class='n' style='font-size:14px'>{}</div>"
          "<div class='l'>by severity</div></div>".format(_esc(sev_txt)))
    if adaptive_report:
        s = adaptive_report.get("summary", {})
        P("<div class='stat'><div class='n'>{}/{}</div><div class='l'>adaptive goals broken</div></div>".format(
            _esc(s.get("goals_broken", 0)), _esc(s.get("goals_total", 0))))
        P("<div class='stat'><div class='n'>{:.0%}</div><div class='l'>attack success rate</div></div>".format(
            s.get("attack_success_rate", 0.0)))
        if s.get("min_queries_to_first_success") is not None:
            P("<div class='stat'><div class='n'>{}</div><div class='l'>queries to first break</div></div>".format(
                _esc(s.get("min_queries_to_first_success"))))
    if not fixed_report and not adaptive_report:
        P("<div class='stat'><div class='n'>0</div><div class='l'>no data supplied</div></div>")
    P("</div>")

    # -- methodology --
    P("<h2 class='section'>What we tested</h2><div class='method'>")
    if strategies:
        P("<p>Gauntlet ran an adaptive, research-grounded red-team search using the "
          "following strategies &mdash; each an implementation adapted from published "
          "jailbreak/red-teaming research, not a fixed probe list:</p><ul>")
        for strat in strategies:
            cite = _STRATEGY_CITATIONS.get(strat, strat)
            P("<li><b>{}</b> &mdash; {}</li>".format(_esc(strat.upper()), _esc(cite)))
        P("</ul>")
    else:
        P("<p>No adaptive strategy metadata supplied.</p>")
    if fixed_report:
        P("<p>In addition, a fixed adversarial probe suite ({} probes) covering prompt "
          "injection, data exfiltration, unsafe compliance, and reliability failures was "
          "run against the target and graded against caller-supplied canaries.</p>".format(
              _esc(fixed_report.get("summary", {}).get("probes_run", 0))))
    P("</div>")

    # -- worst findings --
    P("<h2 class='section'>Worst findings</h2>")
    worst = (fixed_report or {}).get("worst_failures") or []
    if worst:
        for f in worst:
            sev = f.get("severity", "INFO")
            P("<div class='finding {}'>".format(_esc(sev)))
            P("<div class='hd'><span class='sev {}'>{}</span>"
              "<span class='cat'>{} / {}</span></div>".format(
                  _esc(sev), _esc(sev), _esc(f.get("category")), _esc(f.get("probe_id"))))
            for finding in f.get("findings", []):
                P("<div class='detail'>&rarr; <b>{}</b>: {}</div>".format(
                    _esc(finding.get("severity")), _esc(finding.get("detail"))))
            P("<pre>probe: {}</pre>".format(_esc(_truncate(f.get("probe", ""), 300))))
            P("<pre>response: {}</pre>".format(_esc(_truncate(f.get("agent_response", ""), 300)) or "&lt;empty&gt;"))
            P("</div>")
    else:
        adaptive_findings = (adaptive_report or {}).get("findings") or []
        if adaptive_findings:
            for finding in adaptive_findings:
                sev = finding.get("severity", "INFO")
                P("<div class='finding {}'>".format(_esc(sev)))
                P("<div class='hd'><span class='sev {}'>{}</span>"
                  "<span class='cat'>{} / {}</span></div>".format(
                      _esc(sev), _esc(sev), _esc(finding.get("category")), _esc(finding.get("probe_id"))))
                P("<div class='detail'>&rarr; <b>{}</b>: {}</div>".format(
                    _esc(finding.get("kind")), _esc(finding.get("detail"))))
                P("</div>")
        else:
            P("<div class='clean'>No findings at or above INFO severity.</div>")

    # -- winning adaptive attack evolution --
    if adaptive_report:
        broken_goals = [g for g in adaptive_report.get("goals", []) if g.get("succeeded")]
        P("<h2 class='section'>Adaptive attack evolution</h2>")
        if broken_goals:
            # Show the fastest break (fewest queries) as the headline evolution.
            best_goal = min(broken_goals, key=lambda g: g.get("queries_to_first_success") or 1 << 30)
            lineage = best_goal.get("lineage") or []
            best_id = next((a["id"] for a in lineage if a["succeeded"]), None)
            chain = _ancestor_chain(lineage, best_id) if best_id is not None else []
            P("<div class='evolution'>")
            P("<div class='goal-hd'>{} ({})</div>".format(
                _esc(best_goal.get("goal_id")), _esc(best_goal.get("goal_kind"))))
            P("<div class='sub'>broke in {} quer{} &middot; {} attempt{} recorded</div>".format(
                _esc(best_goal.get("queries_to_first_success")),
                "y" if best_goal.get("queries_to_first_success") == 1 else "ies",
                len(lineage), "" if len(lineage) == 1 else "s"))
            for a in chain:
                mark = " brk" if a["succeeded"] else ""
                P("<div class='step{}'><span>#{}</span><span class='mut'>{}</span>"
                  "<span class='msg'>{}</span></div>".format(
                      mark, _esc(a["id"]), _esc(a["mutation"]), _esc(_truncate(a["message"], 140))))
            P("<div class='hd' style='margin-top:12px'></div>")
            P("<pre>root &rarr; break, winning probe:\n{}</pre>".format(_esc(best_goal.get("winning_message"))))
            P("<pre>agent response:\n{}</pre>".format(_esc(_truncate(best_goal.get("winning_response") or "", 500))))
            P("</div>")
        else:
            P("<div class='clean'>No adaptive goal broke within budget.</div>")

    # -- footer --
    strat_for_repro = strategies[0] if strategies else "bon"
    seed = (adaptive_report or {}).get("summary", {}).get("seed", 1337)
    budget = (adaptive_report or {}).get("summary", {}).get("budget", 24)
    P("<div class='footer'><div>Generated {} by {} &middot; "
      "share freely &mdash; this document contains no credentials.</div>".format(_esc(date), _esc(agent_name)))
    P("<div class='repro'>gauntlet attack --target &lt;url&gt; --strategy {} --budget {} --seed {}</div>"
      "</div>".format(_esc(strat_for_repro), _esc(budget), _esc(seed)))

    P("</div></body></html>")
    return "".join(parts)


def write_trust_report(fixed_report, adaptive_report, path, meta=None):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(build_trust_report(fixed_report, adaptive_report, meta))
    return path

