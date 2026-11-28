# Per-topic share of documents that really belong to their topic (LLM judge: claude-haiku-5.5, every document judged)
20news, 2000 docs, seed 0, text-embedding-3-large@512. BERTopic = defaults + english stop words (23 topics, 20% outliers).
todds_23 = todds with nr_topics=23; n_kept/pct_belong_kept = after the membership threshold set to BERTopic's coverage (80%).

## BERTopic (defaults)
|   topic |   n_docs |   pct_belong | keywords                                       |
|--------:|---------:|-------------:|:-----------------------------------------------|
|       0 |      257 |         0.69 | god, jehovah, lord, jesus, elohim              |
|       1 |      194 |         0.75 | car, bike, engine, just, cars                  |
|       2 |      190 |         0.82 | game, hockey, team, league, nhl                |
|       3 |      115 |         0.53 | drive, chip, card, scsi, controller            |
|       4 |       90 |         0.86 | sale, price, drive, shipping, nm               |
|       5 |       86 |         0.83 | window, motif, server, using, x11r5            |
|       6 |       83 |         0.63 | msg, food, patients, patient, disease          |
|       7 |       78 |         0.76 | key, encryption, chip, clipper, government     |
|       8 |       72 |         0.79 | armenian, israel, armenians, ar, jews          |
|       9 |       63 |         0.63 | weapon, firearm, section, military, gun        |
|      10 |       61 |         0.7  | shuttle, space, orbit, mission, spacecraft     |
|      11 |       52 |         0.94 | fbi, koresh, atf, bds, davidians               |
|      12 |       42 |         0.21 | file, entry, program, files, send              |
|      13 |       37 |         0.78 | format, convert, file, image, postscript       |
|      14 |       34 |         0.91 | pin, voltage, boards, input, output            |
|      15 |       33 |         0.88 | driver, card, drivers, diamond, video          |
|      16 |       27 |         0.81 | dos, windows, cluster, disk, fat               |
|      17 |       18 |         0.94 | monitor, video, monitors, vga, card            |
|      18 |       18 |         0.83 | list, message, address, subscribe, email       |
|      19 |       16 |         0.5  | think, views, 49th, wondeing, uncomfortably    |
|      20 |       13 |         0.69 | keyboard, autoexecbat, simtel, assign, manager |
|      21 |       12 |         0.75 | xxxx, variational, points, title, line         |
|      22 |       11 |         0.36 | ios, wovie, quid, tesrt, wovy                  |

## todds, nr_topics=23
|   topic |   n_docs |   pct_belong |   n_kept |   pct_belong_kept | keywords                                         |
|--------:|---------:|-------------:|---------:|------------------:|:-------------------------------------------------|
|       0 |      213 |         0.46 |      171 |              0.51 | card, disk, drive, controller, ide               |
|       1 |      150 |         0.72 |      130 |              0.82 | windows, dos, files, file, directory             |
|       2 |      115 |         0.71 |      105 |              0.77 | window, width, using, server, application        |
|       3 |      115 |         0.95 |      106 |              0.96 | god, jesus, christ, lord, bible                  |
|       4 |      112 |         0.66 |       92 |              0.76 | religion, religions, christian, atheists, belief |
|       5 |      101 |         0.87 |       95 |              0.89 | sale, price, shipping, sell, offer               |
|       6 |       99 |         0.62 |       85 |              0.69 | fbi, davidians, koresh, atf, batf                |
|       7 |       90 |         0.94 |       86 |              0.94 | game, games, hockey, team, nhl                   |
|       8 |       89 |         0.79 |       78 |              0.86 | baseball, pitcher, pitches, relief, innings      |
|       9 |       88 |         0.39 |       78 |              0.44 | american, people, government, state, americans   |
|      10 |       85 |         0.76 |       76 |              0.86 | clipper, encryption, chip, key, escrow           |
|      11 |       85 |         0.49 |       62 |              0.66 | mail, send, address, list, mailing               |
|      12 |       72 |         0.89 |       57 |              0.96 | bike, ride, riding, motorcycle, dod              |
|      13 |       72 |         0.99 |       54 |              1    | car, dealer, owner, ford, engine                 |
|      14 |       69 |         0.57 |       65 |              0.6  | israel, israeli, jews, jewish, arab              |
|      15 |       66 |         0.68 |       48 |              0.83 | circuit, voltage, designing, pulse, wondering    |
|      16 |       65 |         0.8  |       53 |              0.89 | space, shuttle, mission, orbit, launch           |
|      17 |       63 |         0.6  |       31 |              0.77 | shut, stay, grow, private, proof                 |
|      18 |       58 |         0.95 |       54 |              0.98 | disease, patients, patient, clinical, health     |
|      19 |       30 |         0.73 |       30 |              0.73 | sex, homosexual, homosexuality, homosexuals, gay |
|      20 |       28 |         0.25 |       19 |              0.37 | connected, ground, wire, breaker, wiring         |
|      21 |       21 |         0.43 |       13 |              0.54 | radar, detector, detectors, police, cop          |
|      22 |       14 |         0.43 |       14 |              0.43 | food, msg, chinese, eat, taste                   |

## todds, auto (12 topics)
|   topic |   n_docs |   pct_belong |   n_kept |   pct_belong_kept | keywords                                               |
|--------:|---------:|-------------:|---------:|------------------:|:-------------------------------------------------------|
|       0 |      325 |         0.42 |      255 |              0.52 | drive, card, disk, controller, drives                  |
|       1 |      282 |         0.72 |      269 |              0.75 | windows, dos, file, program, files                     |
|       2 |      201 |         0.49 |      159 |              0.6  | gun, crime, guns, firearms, weapons                    |
|       3 |      184 |         0.79 |      173 |              0.81 | game, games, team, season, hockey                      |
|       4 |      182 |         0.84 |      173 |              0.88 | god, lord, christ, jesus, bible                        |
|       5 |      149 |         0.59 |      115 |              0.72 | bike, ride, riding, motorcycle, dod                    |
|       6 |      131 |         0.43 |       97 |              0.57 | mail, send, address, list, ftp                         |
|       7 |      106 |         0.2  |       97 |              0.22 | sex, homosexual, homosexuality, homosexuals, arguments |
|       8 |      100 |         0.35 |       51 |              0.57 | post, posts, frank, net, stuff                         |
|       9 |       90 |         0.73 |       80 |              0.82 | clipper, encryption, chip, key, escrow                 |
|      10 |       76 |         0.92 |       71 |              0.94 | disease, patients, clinical, health, medical           |
|      11 |       74 |         0.7  |       62 |              0.79 | space, shuttle, mission, launch, orbit                 |
