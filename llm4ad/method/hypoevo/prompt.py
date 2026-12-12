"""Stateless prompts: explicit candidates, evidence and bounded shared memory."""
import json


HYPOTHESIS_FORMAT = '''Return <hypothesis>JSON</hypothesis> with exactly these text fields:
observation: distinguish measured evidence from a conjecture based on code;
mechanism: the mechanism you suspect;
intervention: one main implementable change (cross may combine mechanisms);
prediction: exactly "mean_score_increases";
risk: a condition where the change could regress.
The prediction concerns the paired mean score, not proof of the mechanism.
Use valid JSON with double-quoted keys/values. Use plain text, not LaTeX or
backslashes, and keep each field under 100 words. Do not claim an observed
improvement unless the supplied paired evidence shows a positive score delta.
'''


def context(task, template, parents, evidence, summary, extra=()):
    """extra: (title, text) sections an explore step adds after the parents (explore.py)."""
    parts = [f'TASK\n{task}', f'INTERFACE\n```python\n{template}\n```']
    for i, p in enumerate(parents):
        parts.append(f'PARENT {i} (id={p.id}, score={p.score}, niche={p.niche})\n'
                     f'Concept: {p.concept}\n```python\n{p.code}\n```')
    parts += [f'{title}\n{text}' for title, text in extra]
    if evidence:
        parts.append('PAIRED EXPERIMENT RECORDS (observations, not causal proof)\n' +
                     json.dumps(evidence, ensure_ascii=False))
    if summary:
        parts.append('CACHED GLOBAL SUMMARY (may lag recent trials)\n' + summary)
    return '\n\n'.join(parts)


def reflection_prompt(ctx, hypothesis_enabled):
    return [{'role': 'system', 'content': 'You propose a testable algorithm improvement. Do not invent observed failures.'},
            {'role': 'user', 'content': ctx + '\n\n' + (
                HYPOTHESIS_FORMAT + 'Do not output code in this reflection step.' if hypothesis_enabled else
                'Return <reflection>at most three concrete improvement suggestions</reflection>. No code.')}]


DEFAULT_MODULES = 'Use only numpy, math, random, statistics, collections, itertools, functools. '


def modules_rule(modules):
    """The generation prompt's import rule: the task's own module list when it has one (it would otherwise contradict
    the task description, as it did on FrontierOR tasks, which allow ortools, scipy and time)."""
    return DEFAULT_MODULES if modules is None else f'Import only these modules: {", ".join(modules)}. '


def generation_prompt(ctx, operator, proposal='', hypothesis_enabled=True, modules=None):
    action = {
        'reflection': 'Improve parent 0 using the proposed reflection. Keep unrelated mechanisms stable when practical.',
        'summary': 'Improve parent 0 using relevant prior evidence. State when transferring an insight to a new context.',
        'cross': 'Use parent 0 as the foundation and transfer a specific useful mechanism from parent 1 if present.',
        'initialization': 'Generate a feasible initial algorithm.',
        # Hard constraints (constraints.py, G3).
        'counterexample': ('COUNTEREXAMPLE shows a feasible solution parent 0 does not find. Correct the rule the '
                           'DIAGNOSIS in PROPOSAL names so that parent 0 accepts and can reach such solutions, on every '
                           'instance and not only this one. Do not hard-code the solution or the instance. Every '
                           'solution returned must still satisfy all constraints.'),
        # Explore forms (explore.py); README §3.2 X1-X3 and the single-form control.
        'assumption': ('EXPLORE. The algorithms in POPULATION OVERVIEW are close relatives, and the edits listed as '
                       'changing no decision altered code without changing behaviour. Name one implicit assumption '
                       'all of them share (for example which quantity they rank by, which information they ignore, '
                       'or how they break ties), then design a new algorithm that deliberately violates it. State '
                       'the assumption in the concept. Parent 0 is the current best, shown for reference: do not '
                       'make a small edit of it.'),
        'gap': ('EXPLORE. INSTANCE PROFILE lists the search instances where parent 0, the current best, is weakest '
                'compared with the other members, and parent 1 is the member that does best on them. Design an '
                'algorithm aimed at what makes those instances hard for parent 0, using what parent 1 does '
                'differently, without giving up parent 0\'s strengths on the other instances.'),
        'distant': ('EXPLORE. Parents 0 and 1 are competitive members whose per-instance results differ most '
                    '(BEHAVIOUR DIFFERENCE). Build one new algorithm that combines the core decision mechanism of '
                    'each; do not copy either parent with a small change.'),
        'different': ('EXPLORE. Design an algorithm whose core decision rule is fundamentally different from every '
                      'algorithm in POPULATION OVERVIEW. Parent 0 is the current best, shown for reference: do not '
                      'make a small edit of it.'),
    }[operator]
    registered = hypothesis_enabled and '<hypothesis>' in proposal
    instructions = action + '\n' + (
        'The PROPOSAL hypothesis is already registered. Implement it; do not repeat or rewrite the hypothesis.\n'
        if registered else HYPOTHESIS_FORMAT if hypothesis_enabled else
        'Give a concrete algorithm improvement; no hypothesis record required.\n')
    instructions += (
                     'Return <concept>a concise description</concept> followed by exactly one Python code block. '
                     'Keep the supplied function name and signature; place helper definitions/imports inside it. '
                     + modules_rule(modules) +
                     'Do not read files, use the network, or change inputs. Return a valid action on every legal input.')
    return [{'role': 'system', 'content': 'You design executable heuristic algorithms. Higher evaluation scores are better.'},
            {'role': 'user', 'content': ctx + '\n\nPROPOSAL\n' + proposal + '\n\n' + instructions}]


def summary_prompt(task, previous, records):
    return [{'role': 'system', 'content': 'Summarize empirical algorithm experiments without asserting untested causes.'},
            {'role': 'user', 'content': f'TASK\n{task}\nPREVIOUS SUMMARY\n{previous}\n'
             'EXPERIMENTS\n' + json.dumps(records, ensure_ascii=False) +
             '\nReturn <summary>at most 250 words with supported observations, regressions, '
             'conditions, record IDs and unresolved conjectures</summary>. Invalid code is an implementation failure, '
             'not evidence against its proposed algorithmic mechanism. Only records with validated=true are '
             'supported improvements; never call a result significant otherwise, and report p_value as given.'}]


def repair_prompt(task, template, code, report, modules=None):
    """G2: the failed program and the evidence, asking for a corrected one."""
    return [{'role': 'system', 'content': 'You correct optimization programs so that they never return an infeasible solution.'},
            {'role': 'user', 'content': f'TASK\n{task}\n\nINTERFACE\n```python\n{template}\n```\n\nPROGRAM\n```python\n'
             f'{code}\n```\n\nTEST REPORT\n{report}\n\n'
             'Find the cause of the failures and correct it for every legal input, not only for these instances. Keep the '
             'algorithm unless it is the cause. Always keep a complete feasible solution to fall back on, check all '
             'constraints before returning, and return in time. '
             'Return <concept>a concise description</concept> followed by exactly one Python code block with the complete '
             'corrected function. Keep the function name and signature; place helper definitions/imports inside it. '
             + modules_rule(modules) + 'Do not read files, use the network, or change inputs.'}]


def counterexample_text(gap, instance, better, own):
    """G3: what the model sees of an instance where its program is stuck below a known feasible solution."""
    parts = [f"Instance {gap['instance']}: parent 0 ends at objective {gap['objective']:g} (score {gap['score']:.4f}), the same "
             f"value with a much shorter time limit, so more search time does not help. A solution with objective "
             f"{gap['best_objective']:g} (score {gap['best_score']:.4f}) exists."]
    if instance:
        parts.append(f'INSTANCE DATA\n{instance}')
    if better:
        parts.append(f'THE BETTER SOLUTION (the checker accepted it: it satisfies every constraint)\n{better}')
    if own:
        parts.append(f"PARENT 0'S SOLUTION\n{own}")
    return '\n\n'.join(parts)


def diagnosis_prompt(ctx):
    return [{'role': 'system', 'content': 'You find logic errors in optimization programs by tracing them on data.'},
            {'role': 'user', 'content': ctx + '\n\nParent 0 never returns the better solution, or one as good, however long '
             'it runs. Trace its code on that solution: take each part of the solution, run the checks parent 0 applies to '
             'it, with numbers, and find the first one that rejects it although the task allows it, or the step that can '
             'never generate it. If no better solution is shown, find the rule or stopping condition that keeps parent 0 '
             'from improving. Return <diagnosis>the rule, where it is in the code, the numbers that show it, and what '
             'the task allows instead</diagnosis>. Do not output code.'}]
