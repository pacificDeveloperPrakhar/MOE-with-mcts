# training/

Run everything from the `moe_chess_engine` folder.

```bash
python -m training.train                                   # manual dataset, default settings
python -m training.train --use_moe true --epochs 10        # any Config field is a flag
python -m training.train --data_path shard.bag --max_rows 200000
python -m training.predict "<fen>"                         # score every legal move
```

Needs: `pip install torch pandas python-chess`

## Where to add things

| You want to…                          | Edit                                   |
|---------------------------------------|----------------------------------------|
| change a setting or add a new one     | `config.py` (new field = new flag)     |
| change how a board becomes tokens     | `tokenizer.py`                         |
| change the network (layers, MoE, head)| `model.py`                             |
| read a new data format                | `data.py` → write `read_xxx`, add it to `load_rows` |
| change loss / optimizer / schedule    | `train.py`                             |
| use the model from MCTS               | `predict.py` → `score_moves(model, fen)` |

Changes to the original notebook classes are marked `# FIX:` (bug fixes)
and `# ADD:` (new options) in `model.py`.
