DRAFT - LinkedIn version. Not posted. He approves the exact words before anything goes up, and his rule is that every LinkedIn post carries at least one image (a data card of the table would be the natural one; none made yet).

---

I trained a Catan bot on one CPU. No GPU, no cloud, one vCPU with 1 GB of RAM, playing against the open-source Catanatron simulator.

Three things came out of it.

Behaviour cloning got it to 92% against three random bots. Against the bot it copied, it won 10%.

One ply of search on top, about forty lines and no training, took that to 36%.

The number that taught me the most: on games it had never seen, its imitation accuracy went from 55% to 87% after one DAgger round, and its win rate against the same expert barely moved. Matching the expert's move is not the same as playing well.

It still loses two games in three to the built-in search bot, so the next step is depth, not a bigger network.

Full write-up with every number and what each run cost in minutes: https://dev.to/bytetrooper/i-built-a-catan-bot-that-wins-every-game-against-three-random-bots-and-loses-two-in-three-to-the-4ec9

#MachineLearning #ReinforcementLearning #Python #GameAI
