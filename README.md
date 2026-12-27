# VoxLens

Аудиовизуальное распознавание речи при наложении голосов. Проект по курсу «Глубокое обучение», НИУ ВШЭ, 2026 год.

По одной звуковой дорожке и видео лиц можно получить отдельные английские субтитры для нескольких собеседников. В основе проекта лежит [AVSRCocktail](https://github.com/nguyenvulebinh/AVSRCocktail). Восемь адаптеров корректируют признаки после объединения звука и видео и внутри трансформера. Обучались только 1 052 160 параметров адаптеров. Веса исходной модели оставались зафиксированными.

## Ноутбуки

1. [VoxTrain.ipynb](VoxTrain.ipynb) — наложение голосов, устройство адаптера, функция потерь, цикл совместного обучения, выбор эпохи и распознавание записи с тремя участниками.
2. [VoxTest.ipynb](VoxTest.ipynb) — расчёт WER, графики, проверка роли движений губ, распределения реплик между собеседниками и ошибок во время пауз.

[Демонстратор](#демонстратор) работает отдельно. Реализация адаптеров находится в [Bridge.py](voxlens/Bridge.py), распознавание и декодирование — в [Recognizer.py](voxlens/Recognizer.py) и [Decode.py](voxlens/Decode.py).

## Результаты

WER — число замен, пропусков и вставок на 100 слов исходной расшифровки. Чем меньше, тем лучше.

| Набор | Условие | Слов | WER AVSRCocktail | WER VoxLens |
| --- | --- | ---: | ---: | ---: |
| LRS2 | Второй голос громче на 10 дБ, видео сжато H.264 | 3 268 | 19,74% | **11,35%** |
| LRS3 | Второй голос громче на 10 дБ, видео сжато H.264 | 4 856 | 16,35% | **11,06%** |
| EasyCom | Одновременная речь, 19 фрагментов | 335 | 75,52% | **49,85%** |
| AVCocktail | Одновременная речь, 52 фрагмента | 1 183 | 58,07% | **40,83%** |
| LRS2 | Чистая запись | 6 950 | **1,97%** | 2,00% |
| LRS3 | Чистая запись | 10 323 | 1,71% | **1,10%** |

В первых двух строках оценивается тихий участник. Для EasyCom и AVCocktail учитываются обе реплики в заранее размеченных границах. При искусственном наложении голосов на LRS2 у VoxLens 371 ошибка вместо 645 у AVSRCocktail. Если повторять один кадр вместо исходного видео, WER у VoxLens растёт с 11,35% до 71,33%.

На AVCocktail текст для обоих участников получен в 48 из 52 фрагментов у VoxLens и в 28 у AVSRCocktail. Обе реплики без единой ошибки на этих фрагментах не распознала ни одна версия. В отдельных проверках пауз на EasyCom VoxLens приписал слова молчащему участнику в 9 из 343 случаев. Исходная модель во всех 343 случаях оставила ответ пустым.

## Запуск ноутбуков

Команды выполняются из корня репозитория в отдельном окружении Python.

```bash
python -m pip install jupyterlab ipykernel numpy pandas matplotlib rapidfuzz scipy torch sentencepiece safetensors
python -m jupyterlab
```

Для пересчёта таблиц и графиков достаточно [words.csv](results/words.csv). Каждое слово после нормализации заменено числом. В пределах одной записи нумерация общая для разметки и всех ответов, в том числе для разных лиц. Это сохраняет расстояние между последовательностями слов и позволяет поменять ответы местами при проверке выбора говорящего.

В [validation.csv](results/validation.csv) сохранены результаты до начала совместного обучения и после каждой из шести эпох. В [weights](weights) лежат веса до добавления разговоров EasyCom (`FocusPairs`) и после пятой эпохи совместного обучения (`VoxLens`). Оба ноутбука можно выполнить без повторного обучения. Для нового обучения нужны исходные корпуса и подготовленные по ним признаки. Последняя ячейка с распознаванием запускается при наличии подготовленного видео и весов AVSRCocktail.

## Демонстратор

```bash
python -m pip install av opencv-python-headless mediapipe soundfile fastapi uvicorn transformers
```

Скачать файлы по ссылкам и сохранить по указанным путям. Для запуска на своём видео корпуса не требуются.

| Файл | Путь от корня репозитория |
| --- | --- |
| [Веса AVSRCocktail, 1,72 ГБ](https://huggingface.co/nguyenvulebinh/AVSRCocktail/resolve/ae29b16145b4a49fbb8f5f499b4f4971624aee8b/model.safetensors) | `models/cocktail/model.safetensors` |
| [Токенизатор](https://raw.githubusercontent.com/nguyenvulebinh/AVSRCocktail/51107b66864c42687638a00df8dd398ec9210872/src/tokenizer/spm/unigram/unigram5000.model) | `models/cocktail/unigram5000.model` |
| [Словарь](https://raw.githubusercontent.com/nguyenvulebinh/AVSRCocktail/51107b66864c42687638a00df8dd398ec9210872/src/tokenizer/spm/unigram/unigram5000_units.txt) | `models/cocktail/unigram5000_units.txt` |
| [MediaPipe Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) | `models/face/face_landmarker.task` |

```bash
python -m live
```

Открыть в браузере `http://127.0.0.1:8910`, выбрать «Своё видео» и загрузить запись. Распознаются до пяти видимых лиц. Обрабатывается первая минута файла размером до 500 МиБ. Для выбора участника достаточно нажать на рамку вокруг его лица. Обработка выполняется локально.

На своём видео сравниваются ответы двух версий модели. Без расшифровки известно лишь то, что ответы различаются. В примере из доклада есть разметка для сверки. Она используется после распознавания. При воспроизведении текст уточняется каждые 0,64 с. Задержка зависит от оборудования.

### Пример из доклада

В сцене «Тихий голос» совмещены три отдельные записи [Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction) (Meta, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). Фрагменты обрезаны и синхронизированы, громкость второго голоса снижена на 10 дБ. Начало каждого фрагмента, уровни и реплики для сверки указаны в [Scenes.json](live/Scenes.json).

Для сборки нужны файлы `.mp4` и `.wav` с одинаковым именем для каждой строки. Их нужно поместить в одноимённые подпапки `data/roundtable`.

| Подпапка | Имя без расширения |
| --- | --- |
| `improvised_dev_0000_0000` | `V00_S0692_I00000536_P0844A` |
| `naturalistic_dev_0000_0000` | `V00_S0522_I00000477_P0665` |
| `improvised_dev_0000_0000` | `V00_S2091_I00001102_P1282A` |

```bash
python -m live.Make quiet
python -m live
```

Участница в центре задаёт вопрос. Исходная модель приписывает ей часть реплики о математике, которую произносит мужчина слева. VoxLens распознаёт вопрос, хотя ошибается в словах `rhyme` и `sing`. Пример демонстрирует работу интерфейса и не входит в таблицу результатов.

## Данные и источники

- [LRS2, обучение](https://huggingface.co/datasets/MahmoodAnaam/LRS2-Train) и [AVYT](https://huggingface.co/datasets/nguyenvulebinh/AVYT) — подготовка записей с наложением голосов и помехами.
- [EasyCom](https://github.com/facebookresearch/EasyComDataset) — разговоры для совместного обучения. Для выбора эпохи использовались сессии 4 и 12, для проверки — 10 и 11. Остальные восемь сессий использовались для обучения.
- [LRS2, тест](https://huggingface.co/datasets/MahmoodAnaam/LRS2-Test), [LRS3](https://huggingface.co/datasets/mattymchen/lrs3-test) и [AVCocktail](https://huggingface.co/datasets/nguyenvulebinh/AVCocktail) — проверка качества. LRS3 и AVCocktail не использовались для обучения адаптеров.
- [AVSRCocktail](https://github.com/nguyenvulebinh/AVSRCocktail) — исходная модель и токенизатор. Для исходных весов действует [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- [Auto-AVSR](https://github.com/mpc001/auto_avsr) — опорные точки для выравнивания области рта.
- [Golos Text](live/web/fonts/LICENSE) — шрифт интерфейса, SIL Open Font License 1.1.
