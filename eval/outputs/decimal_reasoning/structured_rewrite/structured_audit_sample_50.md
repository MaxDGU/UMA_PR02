# 50-Row Stratified Human Faithfulness Audit Sheet (Structured Step-by-Step)

- **Dataset:** 660 train + 215 val rows (0% test overlap); 824 structured rewrites + 39 `UNRECOVERABLE` abstains + 12 original silent rows (fall back to `My answer is X.`).
- **Automated sanity checks (all 824 OK rows):** 0 answer mismatches, 0 silent math fixes, 0 banned textbook jargon hits, 94.3% / 97.3% agreement with DAX6 coded alignment, max 242 Qwen3 tokens (0 truncations).

---

### 1. `5.61+23` — Child `60251119` (Add D-W, **WRONG**, written: `7.91`, true: `28.61`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`0`, ops=`5.61` / `230`, dplace=`Add`
- **Raw transcript:** 5.61 plus 2 23 then I add that 0, 1 plus 0 is 1, 6 plus 3 is 9, 5 plus 2 is 7. The decimal point 2, 7.91.
- **Structured rewrite:** I lined up 23 on the left under 5.61 and added a 0 at the end (230), then added right to left: 1 + 0 = 1, 6 + 3 = 9, and 5 + 2 = 7. I put the decimal 2 places from the right, so I get 7.91.

### 2. `0.415+52` — Child `60381202` (Add D-W, **WRONG**, written: `0.467`, true: `52.415`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`0.415` / `52`, dplace=`Add`
- **Raw transcript:** 0.415 plus 52. 5, 52, 2 plus 15, I mean 5 is 7. 5 plus 1 is 6. 4 plus nothing is 4. 0. So there's a 0.4, 6, 7.
- **Structured rewrite:** I lined up the numbers on the right (0.415 and 52) and added right to left: 2 + 5 = 7, 5 + 1 = 6, 4 + 0 = 4, and 0. I brought the decimal straight down, so I get 0.467.

### 3. `5.61+23` — Child `60411203` (Add D-W, **WRONG**, written: `5.84`, true: `28.61`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`5.61` / `23`, dplace=`Add`
- **Raw transcript:** 5.61 plus 23. 3-- wait 4, 8, 5. .8.
- **Structured rewrite:** I lined up the numbers on the right (5.61 and 23) and added right to left: 1 + 3 = 4, 6 + 2 = 8, and 5 + 0 = 5. I brought the decimal straight down, so I get 5.84.

### 4. `5.61+23` — Child `80091120` (Add D-W, **WRONG**, written: `5.84`, true: `28.61`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`5.61` / `23`, dplace=`Add`
- **Raw transcript:** 5.61 plus 23. 5.61 plus 23. 1 plus 3 is 4, 6 plus 2 is 8, .5 plus 0 is 5, so .84.
- **Structured rewrite:** I lined up the numbers on the right (5.61 and 23) and added right to left: 1 + 3 = 4, 6 + 2 = 8, and 5 + 0 = 5. I brought the decimal straight down, so I get 5.84.

### 5. `0.415+52` — Child `80091120` (Add D-W, **WRONG**, written: `0.467`, true: `52.415`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`0.415` / `52`, dplace=`Add`
- **Raw transcript:** 0 point… 0 point, 4 15 plus 52. 15, plus 52. 5 plus 2 is 7, 5, 6. 4.0 .4, 0.46 and...
- **Structured rewrite:** I lined up the numbers on the right (0.415 and 52) and added right to left: 5 + 2 = 7, 1 + 5 = 6, then brought down 4 and 0. I brought the decimal straight down, so I get 0.467.

### 6. `5.61+23` — Child `60061108` (Add D-W, **CORRECT**, written: `28.61`, true: `28.61`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`5.61` / `2300`, dplace=`Add`
- **Raw transcript:** 5.61 plus 23. 1 plus 0 is 1, um 6 plus 0 is 6, 5 plus 3 is 8, 2 plus 0 is tw--2. 28.61.
- **Structured rewrite:** I lined up the decimal points (5.61 and 23.00) and added right to left: 1 + 0 = 1, 6 + 0 = 6, 5 + 3 = 8, and 2 + 0 = 2. I brought the decimal straight down, so I get 28.61.

### 7. `5.61+23` — Child `60131114` (Add D-W, **CORRECT**, written: `28.61`, true: `28.61`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`23.00` / `5.61`, dplace=`Add`
- **Raw transcript:** 5.61 plus 23. 23.0 times um plus 5.61. 1 time--no one, 6, 8, 2. 28.61. I can turn the page?
- **Structured rewrite:** I lined up the decimal points (23.00 and 5.61) and added right to left: 0 + 1 = 1, 0 + 6 = 6, 3 + 5 = 8, and 2. I brought the decimal straight down, so I get 28.61.

### 8. `0.415+52` — Child `60470212` (Add D-W, **CORRECT**, written: `52.415`, true: `52.415`, status: `OK`)
- **DAX6 written work:** layout=`0`, align=`nan`, ops=`nan` / `nan`, dplace=`Add`
- **Raw transcript:** Yeah it's been a little bit while once I-- since I've done multiplying with uhh decimals so I'm sort of rusty. Oh this is addition this is so easy. Show your work here. Uhh I'm just gonna write the answer. 0.415 plus 52. So I'll just, 52.415. Easy.
- **Structured rewrite:** I did this in my head and added 0.415 + 52 directly without writing out steps. I kept the decimal before 415, so I get 52.415.

### 9. `12.3+5.6` — Child `60251119` (Add EDD, **WRONG**, written: `68.88`, true: `17.9`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`12.3` / `5.6`, dplace=`Mul`
- **Raw transcript:** 12.3 times 5.6. 6 times 3 is 18, 6 times 2 is 12 plus 1 is 13, 6 times 1 is 6 plus 1 is 7. Drop the 0, a hundred and 23 times 5, 3 times 5 is 15, 5 times 2 is 10 plus 1 is 11. 5 times, 1 is 5, plus 1 is 6. Then you put the number at the bottom and then add. 8 plus 0 is 8, 5 plus 3 is, 5, 6 8, 8, 7 plus 1 is 8, and 6 plus 0 is 6. 2 behind the decimal, so 68, .88. So 68.88.
- **Structured rewrite:** I lined up 12.3 and 5.6 and multiplied: 6 * 3 = 18, 6 * 2 + 1 = 13, 6 * 1 + 1 = 7; put down a 0, then 5 * 3 = 15, 5 * 2 + 1 = 11, 5 * 1 + 1 = 6. I added 738 + 6150 = 6888. I counted 2 places after the decimal, so I get 68.88.

### 10. `24.45+0.34` — Child `60331202` (Add EDD, **WRONG**, written: `.2479`, true: `24.79`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`2445` / `34`, dplace=`Mul`
- **Raw transcript:** 2445 plus 34. 5 plus 4, 9. 3 plus 7. 4 plus 3, 7. 4 2 okay. Um 2 4 s-- 2 4 7 9.
- **Structured rewrite:** I dropped the decimals, lined up 2445 and 34 on the right, and added right to left: 5 + 4 = 9, 4 + 3 = 7, 4 + 0 = 4, and 2 + 0 = 2. I counted 4 digits after the decimal, so I get .2479.

### 11. `12.3+5.6` — Child `60331202` (Add EDD, **WRONG**, written: `1.79`, true: `17.9`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`123` / `56`, dplace=`Mul`
- **Raw transcript:** 123 plus 56. 6 3 9 2 5 7. 1 2 1 79.
- **Structured rewrite:** I dropped the decimals, lined up 123 and 56 on the right, and added right to left: 6 + 3 = 9, 2 + 5 = 7, and 1 + 0 = 1. I counted 2 digits after the decimal, so I get 1.79.

### 12. `24.45+0.34` — Child `60421203` (Add EDD, **WRONG**, written: `24.80`, true: `24.79`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`24.45` / `35`, dplace=`Add`
- **Raw transcript:** 24.45, plus 0.34. Behind the decimal, 10. 4 plus 3 is 7, plus 1 is 8. 4 plus nothing is 4 and 2 plus nothing is 2. Add that decimal back and you get 24.8. You could put.
- **Structured rewrite:** I lined up the numbers as 24.45 and .35 and added right to left: 5 + 5 = 10, so I wrote 0 and carried 1, then 4 + 3 = 7 and 7 + 1 = 8, 4 + 0 = 4, and 2 + 0 = 2. I brought the decimal straight down, so I get 24.80.

### 13. `24.45+0.34` — Child `80290213` (Add EDD, **WRONG**, written: `24.89`, true: `24.79`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`24.45` / `0.34`, dplace=`Add`
- **Raw transcript:** 24.45, plus 0.34. 9, 8, .24. 24.89.
- **Structured rewrite:** I lined up the decimal points (24.45 and 0.34) and added right to left: 5 + 4 = 9, 4 + 3 = 8, and I brought down 24. I brought the decimal straight down, so I get 24.89.

### 14. `24.45+0.34` — Child `60271119` (Add EDD, **CORRECT**, written: `24.79`, true: `24.79`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`24.45` / `0.34`, dplace=`Add`
- **Raw transcript:** 24.45 plus 0.34. 5 plus 4 is 9, 4 plus 3 is 7, add a decimal, 4, 4 plus 0 is 4, and 2 plus nothing is 2. 24.79.
- **Structured rewrite:** I lined up the decimal points (24.45 and 0.34) and added right to left: 5 + 4 = 9, 4 + 3 = 7, 4 + 0 = 4, and brought down the 2. I brought the decimal straight down, so I get 24.79.

### 15. `12.3+5.6` — Child `60570219` (Add EDD, **CORRECT**, written: `17.9`, true: `17.9`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`12.3` / `5.6`, dplace=`Add`
- **Raw transcript:** A hundred 23 plus 56. 9, 7 1 dot dot 17 19.
- **Structured rewrite:** I lined up the decimal points (12.3 and 5.6) and added right to left: 3 + 6 = 9, 2 + 5 = 7, and I brought down 1. I brought the decimal straight down, so I get 17.9.

### 16. `24.45+0.34` — Child `80091120` (Add EDD, **CORRECT**, written: `24.79`, true: `24.79`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`24.45` / `0.34`, dplace=`Add`
- **Raw transcript:** 24.45 plus 0.34. 24.30 f-- 24.45, plus 0.34. 5 plus 4 is 9, 7. 4 plus 0 4. 2, 24.79.
- **Structured rewrite:** I lined up the decimal points (24.45 and 0.34) and added right to left: 5 + 4 = 9, 4 + 3 = 7, 4 + 0 = 4, and brought down 2. I brought the decimal straight down, so I get 24.79.

### 17. `0.826+0.12` — Child `60011107` (Add UDD, **WRONG**, written: `0.948`, true: `0.946`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`0.828` / `0.120`, dplace=`Add`
- **Raw transcript:** 0.826, plus 0.12. I would put 0.826 plus 0--0 point um, 120, since it would still be um 0.12 um 0 plus 8 is 8 and 2 plus 2 is 4 1 plus 8 is 9 add the decimal point so it will be, 0.948.
- **Structured rewrite:** I lined up the decimal points by writing 0.828 and 0.120, and added right to left: 0 + 8 = 8, 2 + 2 = 4, and 1 + 8 = 9. I brought the decimal straight down, so I get 0.948.

### 18. `0.826+0.12` — Child `60411203` (Add UDD, **WRONG**, written: `11.852`, true: `0.946`, status: `UNRECOVERABLE`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`0.826` / `0.120`, dplace=`Add`
- **Raw transcript:** 0.826 plus 0.12. 0, 0, 0, 0, 12, 5, 16, 3, 0, 8. Mhm. 6, 2, 8, 0. 0, 2, 5, 8, 9, 10, 11. 3, I guess 4 numbers behind the decimal. 1, 2, 3 wait ok yeah we're just gonna there's 3 numbers behind the decimal. 8, 5, 2.
- **Structured rewrite:** [FALLBACK: My answer is 11.852.]

### 19. `0.826+0.12` — Child `60421203` (Add UDD, **WRONG**, written: `.838`, true: `0.946`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`.826` / `.012`, dplace=`Add`
- **Raw transcript:** Um, 0.826, plus 0.12. I'm going to add them up. 6.12 so I would… this decimal is right here that decimal... 12, 6 plus, plus 2 is 8. 2 plus 1 is 3. 8 plus 0 is 8. And then you have another decimal. 8 38.
- **Structured rewrite:** I lined up the numbers on the right as .826 and .012 and added right to left: 6 + 2 = 8, 2 + 1 = 3, and 8 + 0 = 8. I brought the decimal straight down, so I get .838.

### 20. `0.826+0.12` — Child `80091120` (Add UDD, **WRONG**, written: `0.838`, true: `0.946`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`0.826` / `0.12`, dplace=`Add`
- **Raw transcript:** 0.8, 26 plus 0.12. .8, 26 plus 0, 0.12 .12 0.12, 6 plus 2, 8. 6 plus 2 is 8, 2 plus 1 is 3, 8 plus 0 is 8, and 0. I don't know it would be 0, 0.8, 26 plus 12,that would be 0 point, 0.8,38.
- **Structured rewrite:** I lined up the numbers on the right (0.826 and 0.12) and added right to left: 6 + 2 = 8, 2 + 1 = 3, 8 + 0 = 8, and brought down 0. I brought the decimal straight down, so I get 0.838.

### 21. `2.46+4.1` — Child `80151211` (Add UDD, **WRONG**, written: `8.56`, true: `6.56`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`2.46` / `4.1`, dplace=`Add`
- **Raw transcript:** 2.46 plus 4.1. You bring down your 6. 4 plus 1 is 5, 2 plus 4 is 8. Um bring down your decimal. 8.56.
- **Structured rewrite:** I lined up the decimal points (2.46 and 4.1) and added right to left: brought down 6, 4 + 1 = 5, and 2 + 4 = 8. I brought the decimal straight down, so I get 8.56.

### 22. `2.46+4.1` — Child `60011107` (Add UDD, **CORRECT**, written: `6.56`, true: `6.56`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`2.46` / `4.10`, dplace=`Add`
- **Raw transcript:** Oh wait I messed up on the--the last problem. Oh okay. Mhm so I would do, 2.46 plus um, 4.10, and then I would do 6 4 plus 1 is 5 ad--add the decimal point 4 plus 2 is 6, 6.56.
- **Structured rewrite:** I lined up the decimal points (2.46 and 4.10) and added right to left: 6 + 0 = 6, 4 + 1 = 5, and 4 + 2 = 6. I brought the decimal straight down, so I get 6.56.

### 23. `2.46+4.1` — Child `60271119` (Add UDD, **CORRECT**, written: `6.56`, true: `6.56`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`2.46` / `4.10`, dplace=`Add`
- **Raw transcript:** 2.46, plus 4.1. Add a 0, 6 plus 0 is 6, 4 plus 1 is 5, add a decimal, 2 plus 4 is 6. 6.56.
- **Structured rewrite:** I lined up the decimal points (2.46 and 4.10) by adding a 0, then added right to left: 6 + 0 = 6, 4 + 1 = 5, and 2 + 4 = 6. I brought the decimal straight down, so I get 6.56.

### 24. `2.46+4.1` — Child `80250107` (Add UDD, **CORRECT**, written: `6.56`, true: `6.56`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`2.46` / `4.10`, dplace=`Add`
- **Raw transcript:** Oh this is easy okay. 2.46 plus 4.1. 6, 5, 6. 6.56.
- **Structured rewrite:** I lined up the decimal points (2.46 and 4.10) and added each column from right to left to get 6, 5, and 6. I brought the decimal straight down, so I get 6.56.

### 25. `14*0.21` — Child `80031113` (Mul D-W, **WRONG**, written: `.5100`, true: `2.94`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`14.00` / `00.21`, dplace=`None`
- **Raw transcript:** Number 5. 14 times 0.2. 14's greater, and it has no decimal. And so the decimal would go right here. 0, 0, 0, 0. 1 times 0 is 0. 1 times 0 is 0. And then we draw that little line there. Um 1 times 4, is 4. 1 times 1 is 1. And then 2, 0, 2, 0. 2 times 4 would be 8. And 2 times 1 would be 2. And then when we add that that'd be 0, that'd be 0. That would be 12. And then that remainder, wait no. remainder. That would be the remainder and then that would be 3. That would be 5. And there would be 4, 1, 2, 3, 4. And the answer is 5.100.
- **Structured rewrite:** I lined up the decimal points (14.00 and 00.21). I multiplied by 1 to get 1400, then without putting a 0 multiplied by 2 to get 2800. I added right to left: 0 + 0 = 0, 0 + 0 = 0, 4 + 8 = 12 (writing 1 and carrying 2), and 1 + 2 + 2 = 5. I counted 4 places after the decimal, so I get .5100.

### 26. `31*3.2` — Child `80031113` (Mul D-W, **WRONG**, written: `992`, true: `99.2`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`31.0` / `3.2`, dplace=`None`
- **Raw transcript:** Number 9. 31 times 3.2. So 31, and this would be 3 and 0. So, 2 times 0 is 0. 2 times 1 is 2. And 2 times 3 is 6. And then we add that 0 that I kept forgetting. 3 times 0 is 0. 3 times 0 is 0 whoa what I already put that down. 3 times 1, that would be 3. 3 times 3 is 9 and then we add that together that would be a 0. 2 9 9. That would be a 1, whoa okay. That would be 1, 9, 9. 992 is the answer.
- **Structured rewrite:** I lined up the decimal points (31.0 and 3.2). I did 2 * 0 = 0, 2 * 1 = 2, and 2 * 3 = 6, then put a 0 and did 3 * 0 = 0, 3 * 1 = 3, and 3 * 3 = 9. I added 620 + 9300 = 9920 and counted 1 place after the decimal to get 992.0, so I get 992.

### 27. `14*0.21` — Child `80171212` (Mul D-W, **WRONG**, written: `394.00`, true: `2.94`, status: `UNRECOVERABLE`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`14.00` / `0.21`, dplace=`Mul`
- **Raw transcript:** Oh 14 times 0.21. 0 times 1 is 0, 1 times 0, 0. 4 um 0. Hm 0, 0, 8. 2 times 3. 0 0 0 0 0 0 1, 4 9 3.
- **Structured rewrite:** [FALLBACK: My answer is 394.00.]

### 28. `31*3.2` — Child `80231216` (Mul D-W, **WRONG**, written: `99.1`, true: `99.2`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`31` / `3.2`, dplace=`Mul`
- **Raw transcript:** 31 times 3.2. 3 times 2, 6. 3 times 3 is uh 1, uh 3. 3 times 3 is 9.
- **Structured rewrite:** I lined up 31 and 3.2 vertically and multiplied: 3 * 2 = 6, 3 * 1 = 3, and 3 * 3 = 9. I added the rows and placed 1 digit after the decimal, so I get 99.1.

### 29. `14*0.21` — Child `80231216` (Mul D-W, **WRONG**, written: `0.42`, true: `2.94`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`14` / `.21`, dplace=`Mul`
- **Raw transcript:** 14 times 0.21. Um 14. .21 times 4. 1 times 1. 2 times 4 is 8. 14 plus 28. Uh, 12. 42, and then... Um 0.21 times 0.42. 42 plus 2 40.
- **Structured rewrite:** I lined up 14 and .21 vertically and multiplied: 14 * 1 = 14 and 14 * 2 = 28 (2 * 4 = 8). I added 14 + 28 = 42 without shifting a place. I placed 2 digits after the decimal, so I get 0.42.

### 30. `14*0.21` — Child `60011107` (Mul D-W, **CORRECT**, written: `2.94`, true: `2.94`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`14` / `21`, dplace=`Mul`
- **Raw transcript:** I would do, 14… 14 times 0.21, I would do 14 times 21. 1 times 4 is 4 uh 1 times 10 is 10, 20 times 4 is 80, 20--uh--20 times 10 is 200. Add those it would um, 4 plus 0 is 4, 8 plus 1 is 9, and 2 uh it'd be 2.94.
- **Structured rewrite:** I dropped the decimals and did 14 * 21: 1 * 4 = 4, 1 * 10 = 10, 20 * 4 = 80, and 20 * 10 = 200. Then I added 4 + 10 + 80 + 200 = 294. I counted 2 digits after the decimal, so I get 2.94.

### 31. `31*3.2` — Child `80201213` (Mul D-W, **CORRECT**, written: `99.2`, true: `99.2`, status: `OK`)
- **DAX6 written work:** layout=`0`, align=`nan`, ops=`nan` / `nan`, dplace=`Mul`
- **Raw transcript:** 3.2 times 1 is 3.2. Oh 31 times 3.2. 3.2 times 1 is 3.2. 3.2 times 3. 2 times 3 is 6. 3 times 3 is 9. 9.6. And then drag the dot to the, to the right side of the 6. 96. 96 plus 3.2. 0 plus 2 is 2. 6 plus 3 is 9. 9 plus 0 is 9. 99.2.
- **Structured rewrite:** I did this in my head by parts: 3.2 * 1 = 3.2, and 3.2 * 3 = 9.6 (2 * 3 = 6, 3 * 3 = 9), then I moved the decimal right 1 place to get 96. I added 96 + 3.2 right to left (0 + 2 = 2, 6 + 3 = 9, 9 + 0 = 9) and kept the decimal point, so I get 99.2.

### 32. `14*0.21` — Child `80270115` (Mul D-W, **CORRECT**, written: `2.94`, true: `2.94`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`14.00` / `0.21`, dplace=`Mul`
- **Raw transcript:** 0.21, times uhh 14 times 0.21. 1 times 0 is 0. 1 times 0 is 0. 4 times 1 4. 1 times 1, 1. 0, 2 times 0, 0. 2 times-- 4 times 2 8. 2 times 1, 2. Then you would get 0, 0, 4, and then you would move the decimal 1. Probably 2.94.
- **Structured rewrite:** I lined up the decimal points (14.00 and 0.21) and multiplied by 1 to get 1400 and by 2 (4 * 2 = 8, 2 * 1 = 2) with zeros to get 28000. Adding gave 29400, and I placed the decimal, so I get 2.94.

### 33. `0.41*0.31` — Child `60011107` (Mul EDD, **WRONG**, written: `191`, true: `0.1271`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`41` / `31`, dplace=`None`
- **Raw transcript:** So I would do-- Oh um 0.41 times 0.31, I would do 41 times 31, um, I would do 1 times 1, uh, 1 times 40 so that'd be 40, uh 30 times 1 30 30 times 40 that'd be 1 20 then I add them, 1 and 4 5 6 7 8 9, that'd be 191.
- **Structured rewrite:** I dropped the decimals and did 41 * 31: 1 * 1 = 1, 1 * 40 = 40, 30 * 1 = 30, and 30 * 40 = 120. Then I added 1 + 40 + 30 + 120 = 191. I left out the decimal point, so I get 191.

### 34. `0.41*0.31` — Child `60231118` (Mul EDD, **WRONG**, written: `1.63`, true: `0.1271`, status: `UNRECOVERABLE`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`.41` / `.31`, dplace=`Add`
- **Raw transcript:** 1.141, times .32. 31. 3, 6 1. 1, 1.63.
- **Structured rewrite:** [FALLBACK: My answer is 1.63.]

### 35. `2.4*1.2` — Child `80250107` (Mul EDD, **WRONG**, written: `7.2`, true: `2.88`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`1.2` / `2.4`, dplace=`Add`
- **Raw transcript:** 1.2 times 2.4. Times 2 is 8. 4 times 1 is 4. Then 2 times 2 is 4. 2 times 1 is 2. 8 9 11 12. 4 5 6 7, 7.2.
- **Structured rewrite:** I lined up 1.2 and 2.4 and multiplied: 4 * 2 = 8 and 4 * 1 = 4, then 2 * 2 = 4 and 2 * 1 = 2 without shifting. Adding 48 + 24 gives 8 + 4 = 12 (carry 1) and 4 + 2 + 1 = 7. I brought the decimal down, so I get 7.2.

### 36. `2.4*1.2` — Child `80270115` (Mul EDD, **WRONG**, written: `28.8`, true: `2.88`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`2.4` / `1.2`, dplace=`Add`
- **Raw transcript:** 2.4 times 1.2. 4 times 2 is 8. 2 times 2 is 4. 4 times 1 is 4. Then 2. Which equals 288. Move the decimal, probably sss once. 28.8, 2.
- **Structured rewrite:** I lined up 2.4 and 1.2 and multiplied: 4 * 2 = 8 and 2 * 2 = 4, then 4 * 1 = 4 and 2 * 1 = 2. Adding gave 288, and I moved the decimal 1 place to the left, so I get 28.8.

### 37. `2.4*1.2` — Child `80290213` (Mul EDD, **WRONG**, written: `2.8`, true: `2.88`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`2.4` / `1.2`, dplace=`Add`
- **Raw transcript:** 2.4 times, 2.4 times 1.2. 4 times 2 equals, 8. 1 2.
- **Structured rewrite:** I lined up the decimal points (2.4 and 1.2) and multiplied each column: 4 * 2 = 8 and 2 * 1 = 2. I brought the decimal straight down, so I get 2.8.

### 38. `2.4*1.2` — Child `60011107` (Mul EDD, **CORRECT**, written: `2.88`, true: `2.88`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`24` / `12`, dplace=`Mul`
- **Raw transcript:** I would do-- 24 times 1.2, I would do 24 times 12 um, 2 times 4 is 8, um 2 times 20 is 40, 1 times f--10 times 40--4 is 40 um, 10 times 20 is 200, so that would be 8 plus 0 is 8 4 plus 4 is 8, add the 2 it'll be 2.88.
- **Structured rewrite:** I dropped the decimals and did 24 * 12: 2 * 4 = 8, 2 * 20 = 40, 10 * 4 = 40, and 10 * 20 = 200. Then I added 8 + 40 + 40 + 200 = 288. I counted 2 digits after the decimal, so I get 2.88.

### 39. `2.4*1.2` — Child `60111113` (Mul EDD, **CORRECT**, written: `2.88`, true: `2.88`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`2.4` / `1.2`, dplace=`Mul`
- **Raw transcript:** 2.4 times 1.2. 2 times 4 equals 8. 2 times 2 equals 4. Add the 0 and 1 times 4 equals 4. 1 times 2 equals 2. Umm 2 plus 2 no 1 plus 2, no 1 plus 1 equals 2. Add the decimal and, the answer is 2.88.
- **Structured rewrite:** I lined up 2.4 and 1.2 and multiplied: 2 * 4 = 8 and 2 * 2 = 4; put a 0, then 1 * 4 = 4 and 1 * 2 = 2. I added the rows to get 288 and counted 1 + 1 = 2 digits after the decimal, so I get 2.88.

### 40. `2.4*1.2` — Child `60251119` (Mul EDD, **CORRECT**, written: `2.88`, true: `2.88`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`2.4` / `1.2`, dplace=`Mul`
- **Raw transcript:** 2.4 times 1.2. 2 times 4 is 8, times 2 is 4, drop the 0. Um, 24 times 1 is 24. 8 plus 0, 8. 4 plus 4 is 8 and 2 plus 0 is 2. 2 behind the decimal so 2.88.
- **Structured rewrite:** I lined up 2.4 and 1.2: 2 * 4 = 8, 2 * 2 = 4; put down a 0, then 24 * 1 = 24. I added 8 + 0 = 8, 4 + 4 = 8, and 2 + 0 = 2. I counted 2 places after the decimal, so I get 2.88.

### 41. `2.4*1.2` — Child `60441209` (Mul EDD, **CORRECT**, written: `2.88`, true: `2.88`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`3`, ops=`24` / `12`, dplace=`Mul`
- **Raw transcript:** 20.4 tenths times 1 whole and 0.2. 4 times 2 equals 8. 2 times 2 equals 4. 1 times 4 equals 4 and 1 times 2 equals 2. 8 plus 0 equals 8. 4 plus 4 equals 8 and 2.8, 2 plus 0 equals 2. And there's 1 number behind, 2 numbers behind the decimal. So that will be 2.88.
- **Structured rewrite:** I dropped the decimals and did 24 * 12: 4 * 2 = 8 and 2 * 2 = 4 to get 48, then 1 * 4 = 4 and 1 * 2 = 2 to get 240. I added right to left: 8 + 0 = 8, 4 + 4 = 8, and 2 + 0 = 2 to get 288. I counted 2 digits after the decimal, so I get 2.88.

### 42. `0.32*2.1` — Child `60011107` (Mul UDD, **WRONG**, written: `0.572`, true: `0.672`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`32` / `21`, dplace=`Mul`
- **Raw transcript:** 0.32 times 2.1. I would do 32, times 21 um 1 times 2 is 2, um 1 times 30 is 32--20 times 2 is 40 um 30 times 20 would be, 500, add those it um 2 plus 0 is 2, 3 plus 4 is 4 5 6 7 and then um, put the 5 so it would be 0.572.
- **Structured rewrite:** I dropped the decimals and did 32 * 21: 1 * 2 = 2, 1 * 30 = 30, 20 * 2 = 40, and 30 * 20 = 500. Then I added 2 + 30 + 40 + 500 = 572. I counted 3 digits after the decimal, so I get 0.572.

### 43. `0.32*2.1` — Child `60071113` (Mul UDD, **WRONG**, written: `.0320`, true: `0.672`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`0.32` / `2.10`, dplace=`None`
- **Raw transcript:** 0.32 times 2.1. Um 2 times 0 is 0, um 0 times 3 is 0, 0 times 0 is 0, bring another 0. 1 times 2 is 2, 1 times 3 is 3, and then 1 times 0 is 0. That is 320. Uh so bring that 2 decimals here, 2 decimals here, 1 2 3 4. Um that's 0 3 2 0. Um okay I don't really know about that one.
- **Structured rewrite:** I lined up the decimal points (0.32 and 2.10) and multiplied: 2 * 0 = 0, 0 * 3 = 0, 0 * 0 = 0, then put a 0 and did 1 * 2 = 2, 1 * 3 = 3, and 1 * 0 = 0 to get 320. I counted 4 digits after the decimal, so I get .0320.

### 44. `2.3*0.13` — Child `80250107` (Mul UDD, **WRONG**, written: `2.99`, true: `0.299`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`0.13` / `2.3`, dplace=`Add`
- **Raw transcript:** 2, ok 0.13 times 2.3. 3 times 3 is 9. 3 times 1 is 3, 0. 3 times 2 is 6. 2 times 1 is 2. 0, 9, 9, 2. Umm let me think I'm supposed to put the decimal. I don't know. Umm I'm just gonna say 2.99. Okay. I'm gonna give that a 2 cause I definitely don't think I did that right.
- **Structured rewrite:** I lined up 0.13 and 2.3 on the right and multiplied: 3 * 3 = 9 and 3 * 1 = 3, then put down a 0 and did 3 * 2 = 6 and 2 * 1 = 2. Adding gives 299, and I put 2 digits after the decimal, so I get 2.99.

### 45. `2.3*0.13` — Child `80290213` (Mul UDD, **WRONG**, written: `2.89`, true: `0.299`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`2.3` / `0.13`, dplace=`Add`
- **Raw transcript:** 2.8 times, 0.3. 3 times 3 equals 9. 3 times 2 equals 15 no not 15. 3 times 2 equals 6. Put the 0. 3 times 1 equals 3. Put the dot down. 2, 9, 6, 7, 8.
- **Structured rewrite:** I lined up the decimal points (2.3 and 0.13) and multiplied: 3 * 3 = 9 and 3 * 2 = 6, then I put a 0 and did 3 * 1 = 3. I combined the rows to get 9, counted 6, 7, 8 for 8, and got 2 in front. I brought the decimal straight down, so I get 2.89.

### 46. `0.32*2.1` — Child `80290213` (Mul UDD, **WRONG**, written: `0.32`, true: `0.672`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`0.32` / `2.1`, dplace=`Add`
- **Raw transcript:** 0.32 times 2.1. 2, 3 times 1 is 1, 3. 0 times 2 equals 0. 0 point . 32, so 1 32.
- **Structured rewrite:** I lined up the decimal points (0.32 and 2.1) and multiplied each column: I brought down 2, 3 * 1 = 3, and 0 * 2 = 0. I brought the decimal straight down, so I get 0.32.

### 47. `2.3*0.13` — Child `60441209` (Mul UDD, **CORRECT**, written: `0.299`, true: `0.299`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`2.3` / `13`, dplace=`Mul`
- **Raw transcript:** 2.3 times 0.13. 3 times 3 equals 9. 3 times 2 equals 6. 1 poin-- 1 times 3 equals 3, and 2 times 1 equals 2. Add 9 plus 0 equals 9. 6 plus 3 equals 9. And 2 plus 0 equals 2. It's 3 numbers behind the decimal so it would be 0.299 thousandths.
- **Structured rewrite:** I lined up 2.3 and 13 on the right and multiplied: 3 * 3 = 9 and 3 * 2 = 6 to get 69, then 1 * 3 = 3 and 2 * 1 = 2 to get 230. I added right to left: 9 + 0 = 9, 6 + 3 = 9, and 2 + 0 = 2 to get 299. I counted 3 digits after the decimal, so I get 0.299.

### 48. `0.32*2.1` — Child `60441209` (Mul UDD, **CORRECT**, written: `0.672`, true: `0.672`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`32` / `21`, dplace=`Mul`
- **Raw transcript:** 0.32 times 21, 2.1 tenths. So 1 times 2 equals 2. 1 times 3 equals 3. 2 times 2 equals 4, and 2 times 3 equals 6. Add em up. Add 32 plus 64 and you get 2 plus 0 equals 2. 4 plus 3 equals 7 and 6 plus 0 equals 6. And there's 3 numbers behind the decimal. So it's 0 whole, 0 wholes and 0.672.
- **Structured rewrite:** I dropped the decimals and did 32 * 21: 1 * 2 = 2 and 1 * 3 = 3 to get 32, then 2 * 2 = 4 and 2 * 3 = 6 to get 640. I added right to left: 2 + 0 = 2, 4 + 3 = 7, and 6 + 0 = 6 to get 672. I counted 3 digits after the decimal, so I get 0.672.

### 49. `0.32*2.1` — Child `80171212` (Mul UDD, **CORRECT**, written: `0.672`, true: `0.672`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`2`, ops=`0.32` / `2.1`, dplace=`Mul`
- **Raw transcript:** Oh 0.32 times 2.1. 2, 3, 0. 4 6 0 2 um 7 6 0. 1 2 3. 3 0 0.672.
- **Structured rewrite:** I lined up 0.32 and 2.1 on the right and multiplied: by 1 I got 032, and by 2 I got 064 shifted over. I added them to get 0672. I counted 3 digits after the decimal, so I get 0.672.

### 50. `2.3*0.13` — Child `80231216` (Mul UDD, **CORRECT**, written: `.2990`, true: `0.299`, status: `OK`)
- **DAX6 written work:** layout=`1`, align=`1`, ops=`2.30` / `0.13`, dplace=`None`
- **Raw transcript:** 2.3 times 0.13. Uh 3 times 0, 0. 3 times 3 is 9. 3 times 2 is 6. Uh, 1 times 0 is 0. 1 times 3 is 3. 1 times 2 is 2.
- **Structured rewrite:** I lined up the decimal points (2.30 and 0.13) and multiplied: 3 * 0 = 0, 3 * 3 = 9, and 3 * 2 = 6, then 1 * 0 = 0, 1 * 3 = 3, and 1 * 2 = 2. I added 690 + 2300 = 2990 and put the decimal point in front, so I get .2990.
