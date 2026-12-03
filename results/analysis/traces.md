# Example games

## Opening guesses

| Strategy | Wordle | Fibble |
|---|---|---|
| S1 random | random from B | random from B |
| S2 max information | SOARE | SOARE |
| S3 expected size | ROATE | ROATE |
| S4 beam expectimax | SLATE | SLATE |
| S5 minimax | RAISE | ROATE |

## One answer, every strategy: CRANE vs the random liar (seed 0)

The lie on a row is *caught* once every candidate left agrees on which tile lied.

```
s2 | random | answer CRANE | seed 0 | won in 7
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. SOARE  ⬜⬜🟩🟨⬜  ⬜⬜🟩🟨🟩   2315 -> 185    tile 5 -> grey   after row 3
 2. TRAIL  ⬜🟩🟩🟨⬜  ⬜🟩🟩⬜⬜    185 -> 38     tile 4 -> yellow after row 3
 3. CEIBA  🟨🟨⬜⬜🟨  🟩🟨⬜⬜🟨     38 -> 11     tile 1 -> yellow after row 6
 4. CAPED  ⬜🟨⬜🟨⬜  🟩🟨⬜🟨⬜     11 -> 7      tile 1 -> grey   after row 6
 5. CANDY  🟩🟨⬜⬜⬜  🟩🟨🟨⬜⬜      7 -> 3      tile 3 -> grey   after row 6
 6. BRACE  ⬜🟩⬜🟨🟩  ⬜🟩🟩🟨🟩      3 -> 1      tile 3 -> grey   same row
 7. CRANE  🟩🟩🟩🟩🟩  solved
```

```
s3 | random | answer CRANE | seed 0 | won in 4
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. ROATE  🟨⬜🟩⬜⬜  🟨⬜🟩⬜🟩   2315 -> 223    tile 5 -> grey   after row 3
 2. CRASH  🟩🟩🟩🟨⬜  🟩🟩🟩⬜⬜    223 -> 4      tile 4 -> yellow same row
 3. EVENT  🟩⬜⬜🟩⬜  🟨⬜⬜🟩⬜      4 -> 1      tile 1 -> green  same row
 4. CRANE  🟩🟩🟩🟩🟩  solved
```

```
s4-p100 | random | answer CRANE | seed 0 | won in 5
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. SLATE  ⬜⬜🟩⬜⬜  ⬜⬜🟩⬜🟩   2315 -> 484    tile 5 -> grey   by the win (row 5)
 2. CAIRN  🟩🟨⬜⬜🟨  🟩🟨⬜🟨🟨    484 -> 33     tile 4 -> grey   by the win (row 5)
 3. SHANK  🟩⬜🟩🟩⬜  ⬜⬜🟩🟩⬜     33 -> 5      tile 1 -> green  after row 4
 4. GELDS  🟨🟨⬜⬜⬜  ⬜🟨⬜⬜⬜      5 -> 2      tile 1 -> yellow by the win (row 5)
 5. CRANE  🟩🟩🟩🟩🟩  solved
```

```
s5 | random | answer CRANE | seed 0 | won in 4
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. ROATE  🟨⬜🟩⬜⬜  🟨⬜🟩⬜🟩   2315 -> 223    tile 5 -> grey   after row 3
 2. CRASH  🟩🟩🟩🟨⬜  🟩🟩🟩⬜⬜    223 -> 4      tile 4 -> yellow same row
 3. EVENT  🟩⬜⬜🟩⬜  🟨⬜⬜🟩⬜      4 -> 1      tile 1 -> green  same row
 4. CRANE  🟩🟩🟩🟩🟩  solved
```

## The adversarial liar beats S2 max information, but not S5

Answers where S2 max information lost to the adversarial liar and S5 won: BOOBY, COWER.

```
s2 | adversarial | answer BOOBY | seed 0 | lost (8 used)
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. SOARE  ⬜⬜⬜⬜⬜  ⬜🟩⬜⬜⬜   2315 -> 686    tile 2 -> grey   after row 6
 2. TUILE  ⬜⬜🟨⬜⬜  ⬜⬜⬜⬜⬜    686 -> 175    tile 3 -> yellow after row 6
 3. CONIA  ⬜⬜⬜⬜⬜  ⬜🟩⬜⬜⬜    175 -> 55     tile 2 -> grey   after row 6
 4. MIDGY  ⬜⬜⬜⬜⬜  ⬜⬜⬜⬜🟩     55 -> 19     tile 5 -> grey   after row 6
 5. SHOWY  ⬜⬜⬜⬜🟩  ⬜⬜🟩⬜🟩     19 -> 8      tile 3 -> grey   after row 6
 6. ABBEY  ⬜🟨⬜⬜🟩  ⬜🟨🟨⬜🟩      8 -> 3      tile 3 -> grey   after row 7
 7. BEBOP  🟩⬜⬜🟨⬜  🟩⬜🟨🟨⬜      3 -> 2      tile 3 -> grey   same row
 8. BOBBY  ⬜🟩⬜🟩🟩  🟩🟩⬜🟩🟩      2 -> 1      tile 1 -> grey   same row
```

```
s5 | adversarial | answer BOOBY | seed 0 | won in 8
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. ROATE  ⬜⬜⬜⬜⬜  ⬜🟩⬜⬜⬜   2315 -> 660    tile 2 -> grey   after row 5
 2. SILEN  ⬜🟨⬜⬜⬜  ⬜⬜⬜⬜⬜    660 -> 181    tile 2 -> yellow after row 5
 3. CHAIR  ⬜⬜⬜🟨⬜  ⬜⬜⬜⬜⬜    181 -> 63     tile 4 -> yellow after row 5
 4. TRIGO  ⬜⬜⬜⬜⬜  ⬜⬜⬜⬜🟨     63 -> 22     tile 5 -> grey   after row 5
 5. BOOAI  🟨🟩🟩⬜⬜  🟩🟩🟩⬜⬜     22 -> 5      tile 1 -> yellow same row
 6. BOOZY  🟨🟩🟩⬜🟩  🟩🟩🟩⬜🟩      5 -> 3      tile 1 -> yellow same row
 7. MOODY  ⬜🟩🟩🟨🟩  ⬜🟩🟩⬜🟩      3 -> 2      tile 4 -> yellow same row
 8. BOOBY  🟩🟩🟩🟩🟩  solved
```

```
s2 | adversarial | answer COWER | seed 0 | lost (8 used)
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. SOARE  ⬜⬜⬜🟨🟨  ⬜🟩⬜🟨🟨   2315 -> 358    tile 2 -> grey   after row 6
 2. TREED  ⬜🟨⬜⬜⬜  ⬜🟨⬜🟩⬜    358 -> 110    tile 4 -> grey   after row 3
 3. AIRER  🟩⬜⬜🟩🟩  ⬜⬜⬜🟩🟩    110 -> 34     tile 1 -> green  same row
 4. LOWPS  ⬜🟩🟨⬜⬜  ⬜🟩🟩⬜⬜     34 -> 14     tile 3 -> yellow after row 6
 5. WOMYN  🟩🟩⬜⬜⬜  🟨🟩⬜⬜⬜     14 -> 8      tile 1 -> green  after row 6
 6. VOCAB  ⬜🟩⬜⬜⬜  ⬜🟩🟨⬜⬜      8 -> 3      tile 3 -> grey   after row 8
 7. HAVOC  ⬜⬜⬜🟨🟩  ⬜⬜⬜🟨🟨      3 -> 2      tile 5 -> green  same row
 8. BOXER  🟨🟩⬜🟩🟩  ⬜🟩⬜🟩🟩      2 -> 1      tile 1 -> yellow same row
```

```
s5 | adversarial | answer COWER | seed 0 | won in 8
 #  guess  shown  true   |B| before -> after   lie              lie caught
 1. ROATE  🟨⬜⬜⬜🟨  🟨🟩⬜⬜🟨   2315 -> 337    tile 2 -> grey   after row 7
 2. SLEER  ⬜⬜⬜🟩🟨  ⬜⬜⬜🟩🟩    337 -> 88     tile 5 -> yellow after row 3
 3. PRIOR  ⬜⬜⬜⬜🟩  ⬜⬜⬜🟨🟩     88 -> 26     tile 4 -> grey   after row 7
 4. MONIC  ⬜🟩⬜⬜⬜  ⬜🟩⬜⬜🟨     26 -> 12     tile 5 -> grey   after row 7
 5. NOMAD  ⬜⬜⬜⬜⬜  ⬜🟩⬜⬜⬜     12 -> 6      tile 2 -> grey   after row 7
 6. ROWDY  🟨🟩⬜⬜⬜  🟨🟩🟩⬜⬜      6 -> 3      tile 3 -> grey   after row 7
 7. FOCAL  🟨🟩🟨⬜⬜  ⬜🟩🟨⬜⬜      3 -> 1      tile 1 -> yellow same row
 8. COWER  🟩🟩🟩🟩🟩  solved
```

