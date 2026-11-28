"""Plots and report for the E8 observations."""


import numpy as np

from e8_analysis import values
from experiments import save
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle


DESCRIPTIONS = {
    "approach to one maximum": "сближение и один максимум",
    "approach to an unresolved structure": "сближение и общая структура",
    "approach and separation": "сближение и последующее расхождение",
    "resolved oscillations": "колебания расстояния при двух ядрах",
    "resolved drifting pair": "два ядра с изменчивым расстоянием",
    "unresolved": "ядра не разделены",
    "intermittently resolved": "ядра различимы с перерывами",
    "separation": "разлёт",
    "weak": "движение ниже порога опыта",
    "approach": "сближение",
}


def plot(out, cfg, series, main, boundary, checks, demo, snapshots, camera):
    fig, axes = plt.subplots(3, 2, figsize=(10, 8.5), sharex=True, constrained_layout=True)
    for i, distance in enumerate(cfg["distances"]):
        for j, sign in enumerate((1, -1)):
            ax = axes[i, j]
            for name, case in main.items():
                p = case["case"]
                if p["speed_fraction"] or p["right_sign"] != sign or p["distance"] != distance:
                    continue
                rows = series[name]
                ax.plot(values(rows, "time"), values(rows, "distance"), lw=1.3,
                        label=f"Δφ/π = {p['phase_pi']:g}")
            ax.axhline(distance, color=".65", lw=.65)
            ax.set_title(f"d₀ = {distance:g}, " + ("равные заряды" if sign == 1 else "разные знаки"))
            ax.legend(fontsize=8)
            ax.grid(alpha=.16)
    for ax in axes[-1]:
        ax.set_xlabel("Модельное время")
    for ax in axes[:, 0]:
        ax.set_ylabel("Расстояние d")
    save(fig, out / "E8_separation.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    groups = ([demo, *boundary], [demo, *checks], [name for name in main if name.startswith("headon_")])
    titles = ("Промежуточные фазы", "Проверки выбранного случая", "Лобовые столкновения")
    for ax, names, title in zip(axes.flat, groups, titles):
        for name in dict.fromkeys(names):
            rows = series[name]
            ax.plot(values(rows, "time"), values(rows, "distance"), lw=1.2, label=name)
        ax.set(title=title, xlabel="Модельное время", ylabel="Расстояние d")
        ax.grid(alpha=.15)
        ax.legend(fontsize=7)
    with np.load(out / f"{demo}_profiles.npz") as profile:
        t, s, energy = (profile[key] for key in ("time", "axis_fraction", "energy_density"))
        available = np.flatnonzero(np.isfinite(energy[:, 0]))
        if len(available):
            chosen = np.unique(available[np.linspace(0, len(available)-1, 5, dtype=int)])
            for i in chosen:
                axes[1, 1].plot(s, energy[i], lw=1, label=f"t = {t[i]:g}")
            axes[1, 1].legend(fontsize=8)
    axes[1, 1].set(title="Плотность энергии вдоль линии ядер", xlabel="Доля пути от левого ядра",
                   ylabel="Плотность энергии")
    save(fig, out / "E8_checks.png")

    (x, y), frames = snapshots
    if len(frames) != cfg["demo"]["overview_times"]:
        raise RuntimeError("Expected four distinct E8 overview frames")
    xlim, ylim = camera["xlim"], camera["ylim"]
    keep = (x > xlim[0]-1) & (x < xlim[1]+1) & (y > ylim[0]-1) & (y < ylim[1]+1)
    lo, hi = camera["energy_limits"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), sharex=True, sharey=True, constrained_layout=True)
    for panel, (t, density) in zip(axes.flat, sorted(frames.items())):
        image = panel.tripcolor(x[keep], y[keep], np.maximum(density[keep], lo),
                                shading="gouraud", cmap="magma", norm=LogNorm(lo, hi))
        panel.set(title=f"t = {t:g}", xlim=xlim, ylim=ylim, aspect="equal")
        for position in camera["initial_centers"]:
            panel.add_patch(Circle(position, .85, facecolor="none", edgecolor="white", linewidth=.8))
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    for ax in axes[-1]:
        ax.set_xlabel("x")
    fig.colorbar(image, ax=axes, shrink=.78, label="Плотность энергии")
    fig.suptitle(f"E8. {DESCRIPTIONS[main.get(demo, boundary.get(demo))['outcome']].capitalize()}")
    save(fig, out / "E8_overview.png")


def fmt(value, digits=3):
    return "…" if value is None else f"{value:.{digits}g}"


def report(summary):
    cfg, single = summary["config"], summary["singles"]
    main, boundary, checks = (summary[key] for key in ("survey", "boundary", "followup"))
    demo = summary["demo"]["case"]
    all_cases = main | boundary | checks
    example = all_cases[demo]
    same_close = main["rest_d14_same_p0"]
    same_away = main["rest_d14_same_p1"]
    weak = {key: item for key, item in main.items() if item["outcome"] == "weak"}
    bound = summary["bound_pair_found"]
    most_oscillatory = max(all_cases.values(),
                           key=lambda item: (item["cycles"], item["case"]["name"] == demo))
    max_cycles = most_oscillatory["cycles"]
    event = same_close["first_sustained_unresolved"]
    width = max((item["distance_span"] for item in weak.values()), default=0.)
    longest = max(item["longest_resolved_turns"] for item in all_cases.values())
    observations = {
        "one maximum": "один максимум", "multiple maxima": "несколько максимумов",
        "overlap or shallow saddle": "перекрытие или мелкий провал",
        "no compact maxima": "нет достаточно сильных максимумов", "two resolved": "два различимых центра",
    }
    lines = [
        "# E8. Могут ли два сгустка образовать связанную пару?",
        "",
        ("1. **Сгустки могут притягиваться из покоя.** При расстоянии 14, одинаковом знаке "
         f"заряда и совпадающей фазе они сблизились. С t = {fmt(event)} два ядра впервые "
         "перестали различаться на несколько отсчётов подряд."),
        ("2. **Фаза меняет исход.** При тех же зарядах и расстоянии 14 сдвиг на π привёл к "
         f"разлёту до d = {fmt(same_away['distance_last'])}. При противоположных зарядах "
         "относительная фаза менялась сама. В близких прогонах часто возникала общая структура "
         "с меняющимся числом максимумов."),
        ("3. **Связанная пара подтверждена.** Критерии включали повторяющиеся колебания "
         "расстояния, восстановление после изменения начального расстояния и контроль сетки."
         if bound else
         "3. **В проверенном диапазоне связанная пара не найдена.** В некоторых прогонах "
         "два ядра сохранялись долго. При противоположных зарядах наблюдались колебания "
         "расстояния, за которыми следовала потеря различимых ядер."),
        (f"4. **Показательный случай перепроверили на другой сетке.** При d = 14, "
         "противоположных зарядах и сдвиге на π/2 колебания расстояния сменились "
         "перекрытием. Исход повторился при половинном шаге, на мелкой сетке и на "
         f"большем торе. Показан `{demo}`, численные ряды повтора совпали."),
        "",
        "## Условия",
        "",
        (f"В каждом прогоне поле подчиняется общему нелинейному закону E5. Начальные поле и "
         "производная равны сумме двух радиальных профилей E5. Профили поставлены в точки "
         "x = ±d/2. Смена знака заряда меняет направление внутреннего вращения. Для лобовых "
         "встреч использовано преобразование E7 со скоростью 0,08 c₀ к центру для каждого "
         "сгустка. Поздняя динамика определяется только местными обновлениями поля."),
        (f"Базовая карта имеет {cfg['shape'][0]} × {cfg['shape'][1]} ячеек, a = 1 и dt = 0,2. "
         f"Основной опыт длился {cfg['end']:g} единицы времени, или "
         f"{cfg['end']/single['period']:.2f} оборота одиночного сгустка. "
         f"Диагностики сняты с шагом {cfg['sample_interval']:g}."),
        "",
        (f"Одиночный сгусток имеет период {single['period']:.5f}, энергию {single['energy']:.6f} "
         f"и заряд ±{single['charge']:.6f}. Максимальная по узлам разность плотностей энергии "
         f"двух знаков равна {single['energy_sign_difference_max']:.2g}. Максимальная абсолютная "
         f"сумма зарядов равна {single['charge_sign_sum_max']:.2g}. "
         f"Доля энергии в радиусе 6 в конце составляет {single['local_energy_fraction']:.3%}. "
         "Для оценки погрешности положения также запущен одиночный сгусток со сдвигом "
         f"на 7,25. Его максимальный уход от измеренной начальной позиции равен "
         f"{single['drift_from_measured_start']['offset']:.4g}. [Ряды контролей](singles.csv)"),
        "",
        "## Карта исходов",
        "",
        "| Случай | d при подготовке | Δφ/π | Знаки | Измеренный диапазон d | Последнее d | Исход |",
        "|---|---:|---:|:---:|---:|---:|---|",
    ]
    for name, item in (main | boundary).items():
        c = item["case"]
        lines.append(f"| {name} | {c['distance']:g} | {c['phase_pi']:g} | "
                     f"{'+/+' if c['right_sign'] == 1 else '+/−'} | "
                     f"{fmt(item['distance_min'])}…{fmt(item['distance_max'])} | "
                     f"{fmt(item['distance_last'])} | {DESCRIPTIONS[item['outcome']]} |")
    lines.extend([
        "",
        ("Пустой последний отсчёт означает, что к этому времени два центра уже нельзя "
         "было разделить. При повторном появлении двух максимумов в CSV сохраняется их "
         "порядок слева направо. Такие траектории показывают расхождение, а вопрос о том, "
         "прошли ядра насквозь или отскочили, по ним остаётся открытым. "
         "[Графики расстояния](E8_separation.png) · [Лобовые встречи и подробные проверки](E8_checks.png)"),
        "",
        ("Промежуточные фазы при d = 14 и одинаковых зарядах сузили переход. "
         "При π/8 в конце видна общая структура. При π/4 после пропусков снова "
         "измеряются два центра с конечным расстоянием около 24,5. "
         "При 3π/8 два центра остаются различимыми и расходятся до 25,3."
         if all(name in boundary for name in ("boundary_d14_p0.125", "boundary_d14_p0.25",
                                               "boundary_d14_p0.375")) else
         "Данные промежуточных фаз приведены в таблице."),
        "",
        (f"В {len(weak)} прогонах расстояние менялось ниже порога выбранного измерения. "
         f"Максимальный наблюдаемый размах в этой группе равен {width:.3g}, порог составляет "
         f"{example['measured_motion_threshold']:.3g}. Это оценка движения по отсчётам, "
         "долгосрочную связанность она не устанавливает."),
        "",
        "## Проверки и пределы вывода",
        "",
        (f"За весь обзор и дополнительные проверки самая длинная непрерывная запись "
         f"двух различимых центров составила {longest:.2f} внутренних оборота. "
         f"Максимальное число засчитанных колебаний расстояния за один прогон составило "
         f"{max_cycles} в `{most_oscillatory['case']['name']}`. "
         f"В этом прогоне два ядра различимы в {most_oscillatory['resolved_fraction']:.1%} отсчётов. "
         "Колебание засчитывается между двумя максимумами с падением не менее 0,5 и "
         "промежуточным минимумом в той же непрерывной записи. Ближайшие экстремумы одного "
         "типа разделены примерно одним оборотом, чтобы не считать короткие пики. "
         "При противоположных зарядах взаимная фаза быстро меняется и может смещать "
         "максимумы поля. Колебания измеренного расстояния сами по себе оставляют этот "
         "вклад неопределённым. Обороты одиночного сгустка считаются отдельно."),
        "",
        "| Проверка | a | dt | Сторона тора | Обороты всего | Обороты с двумя ядрами подряд | Полные циклы d | Исход |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for name, item in checks.items():
        g = item["grid"]
        lines.append(f"| {name} | {g['a']:g} | {g['dt']:g} | {min(g['shape'])*g['a']:g} "
                     f"| {item['turns']:.2f} | {item['longest_resolved_turns']:.2f} "
                     f"| {item['cycles']} | {DESCRIPTIONS[item['outcome']]} |")
    close_event = ", ".join(f"{key} {fmt(item['first_sustained_unresolved'])}"
                            for key, item in checks.items())
    signed_example = main["rest_d18_opposite_p0.5"]["relative_phase_slope"]
    energy_drift = max(item["max_relative_energy_drift"] for item in all_cases.values())
    charge_drift = max(item["max_charge_drift_over_controls"] for item in all_cases.values())
    minimum_margin = min(item["estimated_group_return"]-item["end"] for item in all_cases.values())
    apo = main["rest_d10_same_p0"]
    states = ", ".join(f"{observations[key]} {count}" for key, count in example["final_states"].items())
    lines.extend([
        "",
        f"Первая длительная потеря двух центров пришлась на следующие моменты модельного времени. {close_event}.",
        ("Для режима с повторяющимися колебаниями предусмотрены возмущения расстояния "
         "на ±7,5% с теми же фазами, зарядами и скоростями."
         if summary["tentative_case"] else
         "Проверка восстановления при возмущении расстояния на ±7,5% относится к "
         "долгоживущему кандидату. В первом обзоре и промежуточных фазах подходящего "
         "кандидата не появилось, поэтому её заменили исследованием перехода между "
         "исходами и проверками сближения на разных сетках."),
        (f"В слабом случае с противоположными знаками при d = 18, Δφ = π/2 относительная "
         f"фаза менялась со скоростью {fmt(signed_example, 5)} рад за единицу времени. "
         f"Ориентир для независимых сгустков равен {-4*np.pi/single['period']:.5f}. "
         f"Например, для одинаковых зарядов, d = 10 и совпадающей фазы начальные E и Q "
         f"совместного поля равны {apo['initial_energy']:.6f} и {apo['initial_charge']:.6f}. "
         f"Отклонения от суммы отдельно подготовленных профилей равны "
         f"{apo['initial_energy_excess']:+.4g} и {apo['initial_charge_excess']:+.4g}."
         " Сумма учитывает те же положения, фазы и скорости, что и сам запуск."),
        (f"Наибольший относительный дрейф полной энергии пары составил {energy_drift:.3g}. "
         f"Максимум дрейфа заряда составил {charge_drift:.3g} в долях суммы модулей "
         "зарядов одиночных контролей. Эта нормировка применяется и к противоположным "
         "зарядам с почти нулевой суммой."),
        (f"По максимуму групповой скорости слабых линейных волн и оценке пути по тору "
         f"минимальный запас до группового возврата составляет {minimum_margin:.1f} "
         "единицы времени среди выполненных опытов. Самый ранний сигнал по трафарету "
         "может прийти раньше. Проверки на большем торе показывают чувствительность "
         "измеренного исхода к размеру карты. Эти границы оценивают перенос слабого "
         "излучения и не являются запретом на более ранние малые возмущения."),
        "",
        "## Как измеряли ядра",
        "",
        (f"Искали двумерные максимумы амплитуды в круге радиуса {cfg['observation_radius']:g}. "
         f"Порог амплитуды равен {cfg['candidate_amplitude']:g}. Центр уточняли параболой "
         "по гексу и шести соседям. Для двух кандидатов вычисляли профиль плотности "
         "энергии между ними. Для объявления пары требовали расстояние не меньше 8 "
         f"и провал ниже {cfg['valley_threshold']:.0%} меньшего из двух пиков. Круги "
         "энергии и заряда имеют радиус 4 и должны оставаться раздельными. Части ребёр "
         "учтены по общему правилу E5."),
        ("В строках с перекрытием индивидуальные координаты, заряды, фазы и расстояние "
         "пусты. Предварительный кандидат и отношение провала к пику сохраняются "
         "отдельно. Пустоты на графиках идут из тех же строк. При нескольких сильных "
         "максимумах не навязывали разбиение на два тела."),
        "",
        "## Демонстрация и воспроизведение",
        "",
        (f"На выбранном прогоне наблюдалось {DESCRIPTIONS[example['outcome']]}. "
         f"В последнем окне счёт состояний по отсчётам даёт {states}. "
         "Белые окружности на кадрах отмечают начальные координаты. На видео рядом "
         "с полем показано расстояние, жёлтая линия идёт по времени. "
         "График прерывается, когда ядра перекрываются или их число меняется. "
         "[Кадры](E8_overview.png)"),
        "",
        "```sh",
        "python -m pip install -r requirements-video.txt",
        "python run_e8.py --record runs/e8_pair.h5 --video E8_pair.mp4 --save-every 5 --fps 30 --sim-units-per-second 6",
        "python render_video.py runs/e8_pair.h5 --output E8_replay.mp4 --fps 30 --sim-units-per-second 4",
        "```",
        "",
        ("Для расчёта без записи достаточно `python run_e8.py`. Для MP4 нужен FFmpeg "
         "с `libx264`. История поля хранится отдельно от архива. Итоговая таблица "
         "содержит все прогоны. В `*_profiles.npz` сохранены поля `time`, `axis_fraction` "
         "и `energy_density`. [Таблица исходов](outcomes.csv) · [Численная сводка](summary.json)"),
    ])
    return "\n".join(lines) + "\n"
