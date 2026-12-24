# Addendum 4 to PLAN_SEALED.md (bb6b450c...), written 2026-12-24T11:07:53Z: BBOXX is started a second time after a technical failure
1. **What happened.** RUL-S4b_bboxx ran 40 minutes and was stopped by its own time limit at 11:02:05Z before the program had written any result (return code -9, out.bin empty). My estimate of 12 minutes was wrong; whoever starts the run measured about 1.3 splits a minute from outside. The printed log of the run may show numbers of single splits. **Nobody has opened it** (runner: SEALED_READ_ME_FIRST.txt in the result folder; I read only that file). It will be opened after the second run has been read, if at all, and none of its numbers is used.
2. **Repair, nothing else changes.** The splits start in the order of their numbers (same seeds as before), no new split starts after 25 minutes, every split that was begun is finished and counted, and the result is written then. The plan's 50 splits become as many as fit, expected 25 to 32; the number is decided by the clock and printed. The splits with trees are the first ten, as before. Questions, data, settings, rules, criteria and the reader are those of the plan and addenda 1 to 3.
3. The second run has the name RUL-S4c_bboxx, limit 45 minutes. N-CMAPSS (RUL-S4a) has been read at 10:33Z; nothing in this addendum follows from it.
4. **SHA-256 of the program** (only sealed.py differs from addendum 3):
a4f5a41398c5d4d6b6ec845344664239ea5d243af84122ac217849d108d6cc37  bboxx_files.py
95028bf475c9b5dc8490677ab6d06ad0cd0284c01272f23ef5a5acd2cb3cf2ba  data.py
bedae5674862d36d4c3fdf9686c9552cec5dff7991f2b2ebe62c6e060f499bab  fetch.py
4550108291757346527c9cc039d905dcdd6704f7fb3de5c7d60cd11fbeab51e5  loaders.py
cbbd99d1194757dc4eafd66d7edb29787f789e60accc74d1a0f69d5bda09a6c5  plane.py
ecfd890cf2ec3d7cecbc091f585f4918bc2dd4ae489557519a80469425ba428b  rul.py
c98f59734b865dbb601b39486e43bcc7b2d828461b0776e85732aead08b6206a  rules.py
bc77c9390b5f78a82a829be261ac0c5f98115408aad14887a5558337d42348db  sealed.py
56369b7eb8c58d92ab4f6c4028a937688132c155715f43744a0fcd4b229515f1  synth_batt.py
d02c189c2cb734fd5285a8c79b4b7ce432d9805a1f10f4fac2161780c3f173ca  tasks.py
da39279077761286c24413827fd6547c4aaef2dca3f430a388d3fb7e4d214165  plane.cpp
reader: d188fd8e4fb9735a8252ab1b16fdd2f753418d9f62c766bd3ad3bd9792970d50  judge/sealed_read.py
