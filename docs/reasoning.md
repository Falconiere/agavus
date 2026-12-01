# Reasoning with cited rules

After the normal area-aware decision accepts an area, the engine extracts named facts and
their spans from the question. It selects the first rule in that area whose conditions are
all present. Each rule names the exact statutory reference required to support its fixed
conclusion. [Rules](../src/agavus/reason/rules.py) · [Chain construction](../src/agavus/reason/chain.py)

| Rule | Required facts | Reference in the corpus |
| --- | --- | --- |
| R-24A | Existing protective measure and breach | Lei 11.340/2006, art. 24-A |
| R-22 | Domestic violence, family context and urgency | Lei 11.340/2006, art. 22 |
| R-19 | Request for a protective measure | Lei 11.340/2006, art. 19 |
| R-AP | Disqualification campaign and obstruction of contact | Lei 12.318/2010, art. 2 |
| R-1699 | Review of fixed support after a financial change | Lei 10.406/2002, art. 1.699 |

For example, a question containing both the existing-measure and breach facts can
trigger R-24A. The answer shows the rule identifier, its fixed conclusion, the spans it
matched and the stored text of art. 24-A. If the cited provision is missing, the engine
defers. When no rule matches, the engine searches for an excerpt instead. The
[answer checks](response-quality.md) apply to both paths.

Fact extraction is deliberately conservative. A negation applies only inside its clause;
facts in another clause remain available. A fact under a conditional or hypothetical
(`se`, `caso`, `suponha`) does not ground a rule. If the same required fact is asserted and
negated, it is treated as disputed and no rule may use it. Rules never predict an outcome
for an individual: they only display the fixed statutory statement after the router has
accepted the rule's area. Thus a family-law rule cannot bypass the Maria da Penha routing
ceiling, and vice versa.
