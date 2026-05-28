Начинаем тестирование моделей на ИДЕАЛЬНЫХ данных (Teacher Forcing)...
Протестирована: hid=16, lay=1, Lf=10, Lb=50 | Ideal RMSE: 22.64
Протестирована: hid=16, lay=2, Lf=10, Lb=50 | Ideal RMSE: 43.57
Протестирована: hid=32, lay=1, Lf=10, Lb=50 | Ideal RMSE: 28.81
Протестирована: hid=32, lay=2, Lf=10, Lb=50 | Ideal RMSE: 43.14
Протестирована: hid=64, lay=1, Lf=10, Lb=50 | Ideal RMSE: 24.26
Протестирована: hid=64, lay=2, Lf=10, Lb=50 | Ideal RMSE: 46.85
Протестирована: hid=128, lay=1, Lf=10, Lb=50 | Ideal RMSE: 31.73
Протестирована: hid=128, lay=2, Lf=10, Lb=50 | Ideal RMSE: 38.81
Протестирована: hid=16, lay=1, Lf=30, Lb=50 | Ideal RMSE: 43.02
Протестирована: hid=16, lay=2, Lf=30, Lb=50 | Ideal RMSE: 48.79
Протестирована: hid=32, lay=1, Lf=30, Lb=50 | Ideal RMSE: 36.43
Протестирована: hid=32, lay=2, Lf=30, Lb=50 | Ideal RMSE: 46.77
Протестирована: hid=64, lay=1, Lf=30, Lb=50 | Ideal RMSE: 30.47
Протестирована: hid=64, lay=2, Lf=30, Lb=50 | Ideal RMSE: 48.31
Протестирована: hid=128, lay=1, Lf=30, Lb=50 | Ideal RMSE: 35.51
Протестирована: hid=128, lay=2, Lf=30, Lb=50 | Ideal RMSE: 49.98
Протестирована: hid=16, lay=1, Lf=10, Lb=100 | Ideal RMSE: 33.99
Протестирована: hid=16, lay=2, Lf=10, Lb=100 | Ideal RMSE: 46.21
Протестирована: hid=32, lay=1, Lf=10, Lb=100 | Ideal RMSE: 30.54
Протестирована: hid=32, lay=2, Lf=10, Lb=100 | Ideal RMSE: 47.98
Протестирована: hid=64, lay=1, Lf=10, Lb=100 | Ideal RMSE: 30.81
Протестирована: hid=64, lay=2, Lf=10, Lb=100 | Ideal RMSE: 47.37
Протестирована: hid=128, lay=1, Lf=10, Lb=100 | Ideal RMSE: 42.06
Протестирована: hid=128, lay=2, Lf=10, Lb=100 | Ideal RMSE: 46.52
Протестирована: hid=16, lay=1, Lf=30, Lb=100 | Ideal RMSE: 44.02
Протестирована: hid=16, lay=2, Lf=30, Lb=100 | Ideal RMSE: 60.58
Протестирована: hid=32, lay=1, Lf=30, Lb=100 | Ideal RMSE: 46.78
Протестирована: hid=32, lay=2, Lf=30, Lb=100 | Ideal RMSE: 43.80
Протестирована: hid=64, lay=1, Lf=30, Lb=100 | Ideal RMSE: 40.44
Протестирована: hid=64, lay=2, Lf=30, Lb=100 | Ideal RMSE: 46.21
Протестирована: hid=128, lay=1, Lf=30, Lb=100 | Ideal RMSE: 34.80
Протестирована: hid=128, lay=2, Lf=30, Lb=100 | Ideal RMSE: 46.09
Протестирована: hid=16, lay=1, Lf=50, Lb=100 | Ideal RMSE: 50.26
Протестирована: hid=16, lay=2, Lf=50, Lb=100 | Ideal RMSE: 46.06
Протестирована: hid=32, lay=1, Lf=50, Lb=100 | Ideal RMSE: 47.41
Протестирована: hid=32, lay=2, Lf=50, Lb=100 | Ideal RMSE: 45.59
Протестирована: hid=64, lay=1, Lf=50, Lb=100 | Ideal RMSE: 46.01
Протестирована: hid=64, lay=2, Lf=50, Lb=100 | Ideal RMSE: 46.94
Протестирована: hid=128, lay=1, Lf=50, Lb=100 | Ideal RMSE: 43.77
Протестирована: hid=128, lay=2, Lf=50, Lb=100 | Ideal RMSE: 46.81
Протестирована: hid=16, lay=1, Lf=70, Lb=100 | Ideal RMSE: 49.32
Протестирована: hid=16, lay=2, Lf=70, Lb=100 | Ideal RMSE: 51.41
Протестирована: hid=32, lay=1, Lf=70, Lb=100 | Ideal RMSE: 46.63
Протестирована: hid=32, lay=2, Lf=70, Lb=100 | Ideal RMSE: 49.47
Протестирована: hid=64, lay=1, Lf=70, Lb=100 | Ideal RMSE: 45.41
Протестирована: hid=64, lay=2, Lf=70, Lb=100 | Ideal RMSE: 50.66
Протестирована: hid=128, lay=1, Lf=70, Lb=100 | Ideal RMSE: 48.14
Протестирована: hid=128, lay=2, Lf=70, Lb=100 | Ideal RMSE: 46.49

=== ТОП-15 ЛУЧШИХ МОДЕЛЕЙ НА ИДЕАЛЬНЫХ ДАННЫХ ===
    lookback  lookforward  hidden_size  num_layers  Ideal_RMSE
0         50           10           16           1   22.642469
1         50           10           64           1   24.256214
2         50           10           32           1   28.810766
3         50           30           64           1   30.465721
4        100           10           32           1   30.543324
5        100           10           64           1   30.808823
6         50           10          128           1   31.729152
7        100           10           16           1   33.985384
8        100           30          128           1   34.798524
9         50           30          128           1   35.513404
10        50           30           32           1   36.430558
11        50           10          128           2   38.807155
12       100           30           64           1   40.437589
13       100           10          128           1   42.059862
14        50           30           16           1   43.016836