<!-- Add to every card and the GitHub README on release day. Check final numbers first: keep "none of the 100" only if the final gate shows 0 hard refusals. Handle: p e w vs pew still to confirm with Jeremy. -->

## 🙏 Standing on the shoulders of giants
None of this exists without **Philipp Emanuel Weidmann (p e w)** and Heretic. Thank you, Philipp. Rest in peace. 🕯️

## ⚠️ Zero refusals. Please be responsible.
This is my first fine tune ever, and in our test runs it refused **none** of the 100 harmful prompts. Stock Qwen4 refused 98 of those same prompts.

We didn't trick it with a clever prompt. Every model like this has one direction inside it that decides when to say no. We found that direction and cut it out of every layer, right in the weights. Then we fine tuned it so everything else about the model stayed the same (KL 0.156 from stock).

This is an incredibly intelligent and creative model, and there's no safety net left in it. What you do with it is on you. Use it to improve the world, not to hurt it.

Jeremy "ShoeMoney" Schoemaker
