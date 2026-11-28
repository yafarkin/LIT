"""Plot and explain the numerical E7 results."""

import numpy as np

from e7_analysis import E6_CASES, array, read_rows
from experiments import save
from matplotlib import pyplot as plt

LEVELS = {
    "base": ("Базовая сетка", "#13777a", "o"),
    "half": ("Половинный шаг времени", "#af5721", "s"),
    "fine": ("Мелкая сетка", "#5854a3", "^"),
}


def render(out, summary):
    cfg, clocks = summary["config"], summary["clocks"]
    fig, ax = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    inset = ax.inset_axes([.12, .48, .43, .36])
    theory_x = np.linspace(0, .315, 350)
    ax.plot(theory_x, 100 * (1 - np.sqrt(1 - theory_x**2)), color="#323d42",
            lw=1.5, label="Непрерывная модель")
    inset.axhline(0, color="#868d90", lw=.9)
    for level, (label, color, marker) in LEVELS.items():
        cases = [clocks[f"{level}_v{speed:g}"] for speed in cfg["speed_fractions"]]
        x = [case["fits"]["full"]["beta"] for case in cases]
        y = [case["fits"]["full"]["slow_center_pct"] for case in cases]
        spread = [case["reading_spread"] for case in cases]
        err = [s["rate_windows_pct"] + s["readout_pct"] for s in spread]
        ax.errorbar(x, y, yerr=err, fmt=marker, ms=6, capsize=3, color=color,
                    label=label, zorder=4)
        residual = [case["fits"]["full"]["excess_slow_pct"] for case in cases]
        residual_err = [s["theory_deviation_windows_pct"] + s["readout_pct"] for s in spread]
        inset.errorbar(x, residual, yerr=residual_err, ls="none", marker=marker,
                       ms=4, capsize=2, color=color)
    inset.set(xlim=(-.009, .31), ylim=(-.006, .078), ylabel="Разность, п.п.",
              title="Отклонение от кривой")
    inset.tick_params(labelsize=8)
    inset.grid(alpha=.18)
    ax.set(xlabel="Измеренная скорость центра / c₀",
           ylabel="Замедление внутренней фазы, %",
           xlim=(-.01, .318), ylim=(-.12, 5.18))
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=.18)
    save(fig, out / "E7_clock_rate.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.55), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, level in zip(axes, E6_CASES):
        rows = read_rows(out / f"E6_comparison_{level}.csv")
        time = array(rows, "time")
        time -= time[0]
        for key, label, color in (
                ("observed_phase", "Измерено в E6", "#13777a"),
                ("motion_phase", "Движение по E7", "#323d42"),
                ("residual_phase", "Разность", "#a95824")):
            ax.plot(time, array(rows, key), lw=1.5, label=label, color=color)
        ax.plot(time, array(rows, "residual_trend"), lw=1.2, ls="--",
                color="#a95824", label="Тренд разности")
        ax.axhline(0, color="#8e9699", lw=.7)
        ax.set(title=LEVELS[level][0], xlabel="Время от начала окна E6")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Изменение фазы, рад")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncol=4, frameon=False, fontsize=9)
    save(fig, out / "E7_E6_comparison.png")


def report(summary):
    cfg, clocks, comparison = (summary[key] for key in ("config", "clocks", "E6"))
    speed_labels = cfg["speed_fractions"][1:]
    moving = [clocks[f"base_v{speed:g}"]["fits"]["full"] for speed in speed_labels]
    e6 = comparison["base"]
    late = e6["interval"]
    amounts = [case["trend"]["explained_fraction"] for case in comparison.values()]
    spreads = [case["trend"]["residual"] for case in comparison.values()]
    end_spreads = [case["endpoint"]["residual"] for case in comparison.values()]
    fine_e6 = comparison["fine"]
    base_clock = clocks["base_v0.148"]
    fine_clock = clocks["fine_v0.148"]
    check_angle = clocks["base_angle30"]["fits"]["full"]
    mirror = clocks["base_mirror"]["fits"]["full"]
    primary_fit = base_clock["fits"]["full"]
    e5 = clocks["base_v0"]["E5_sample"]
    e5_ref = summary["E5_reference"]
    e5_phase_turns = e5["center_phase_unwrapped"] / (2 * np.pi)
    min_turns = min(case["late_turns"] for case in clocks.values())
    min_wrap = min(case["torus"]["shortest_group_return_estimate"] for case in clocks.values())
    max_near_loss = max(case["localization"]["near_initial_relative_max_loss"] for case in clocks.values())
    max_e_drift = max(case["conservation"]["max_rel_energy"] for case in clocks.values())
    max_q_drift = max(case["conservation"]["max_abs_charge"] for case in clocks.values())
    largest_diff = max(abs(case["fits"]["full"]["excess_slow_pct"]) for case in clocks.values())
    lines = [
        "# E7. Ход свободно движущихся часов",
        "",
        ("1. **Движущийся сгусток сохраняет более медленный ход.** После начальной перестройки "
         f"замедление на базовой сетке выросло с {moving[0]['slow_center_pct']:.3f}% при скорости "
         f"{moving[0]['beta']:.3f} c₀ до {moving[-1]['slow_center_pct']:.3f}% при "
         f"{moving[-1]['beta']:.3f} c₀. Ядра сохранялись как минимум {min_turns:.2f} позднего оборота."),
        ("2. **Релятивистская кривая близка к измерениям.** На проверенных сетках часы "
         f"шли немного медленнее прогноза, самое большое отклонение составило {largest_diff:.3f} "
         "процентного пункта. Отклонение растёт со скоростью. В таблице отдельно показаны изменения "
         "из-за выбора окна, метода чтения и разрешения."),
        (f"3. **Движение объясняет от {min(amounts):.0%} до {max(amounts):.0%} позднего тренда E6.** "
         f"Между выбранными концами окна после вычитания движения остаётся от "
         f"{min(end_spreads):+.3f} до {max(end_spreads):+.3f} рад во всех трёх конфигурациях. "
         f"Однако дополнительный тренд на мелкой сетке равен {fine_e6['trend']['residual']:+.3f} рад "
         f"на всём окне при чувствительности {fine_e6['uncertainty']['envelope']:.3f} рад. "
         "Устойчивый дополнительный ход после удара при данной точности не разрешён."),
        "",
        "## Постановка и чтение фазы",
        "",
        ("Для начального состояния использованы F и F′ из краевой задачи E5. Лоренцево преобразование "
         "задаёт поле и его производную только в момент старта. Затем каждое поле свободно "
         "эволюционирует по нелинейной схеме E5. Максимальная невязка проверки начальной "
         f"производной центральной разностью составила {summary['initial_derivative_error']:.2g}."),
        (f"Карта и шаги совпадают с конфигурациями E6. Базовая сетка имеет {cfg['shape'][0]} × "
         f"{cfg['shape'][1]} ячеек. Первая проверка делит dt пополам. Мелкая сетка с "
         f"a = {cfg['fine_a']:g} использует тот же половинный шаг времени и те же физические "
         f"периоды. Прогоны длились до t = {cfg['end']:g}, подгонка начиналась при "
         f"t = {cfg['late_start']:g}. В CSV шаг записи равен {cfg['sample_interval']:g}."),
        (f"При t = {e5['time']:g} покоящийся контроль даёт "
         f"{e5['e5_nodal_fraction']:.8f} энергии в узлах радиуса 6 и {e5_phase_turns:.6f} оборота. "
         f"Сохранённый базовый E5 даёт {e5_ref['final_fraction']:.8f} и {e5_ref['turns']:.6f}. "
         "Энергия и заряд E5 проверены в тех же единицах."),
        "",
        ("Центр вычисляют по энергии в плавно взвешенном окне радиуса 8. Индексы окна периодические, "
         "а координаты центра остаются развёрнутыми при переходе через шов. "
         "Периодическое считывание проверено на копиях одного поля, сдвинутых через оба шва. "
         "Скорость получают из "
         "наклона траектории центра. Частоту получают из наклона развёрнутой фазы в том же окне."),
        ("Основная фаза берётся кубической интерполяцией поля в центре. Для второй оценки используют "
         "поле в узлах радиуса 6 и вещественный шаблон F. Пространственный градиент фазы измеряют "
         "по двум направлениям рёбер внутри радиуса 4 и вычитают его из фаз узлов перед "
         "вычислением перекрытия. Оба метода используют только поле на текущем отсчёте. "
         "Частоты делятся на частоту контрольного сгустка в покое на той же сетке и в том же окне. "
         "Фаза описывает ход поля вдоль траектории центра."),
        "",
        "## Частота, скорость и точность",
        "",
        ("| Начальное v/c₀ | Измеренное v/c₀ | Ω/Ω₀ | Перв. / втор. половина, v/c₀ "
         "| Перв. / втор. половина, замедление % | Замедление, % | Прогноз, % | Разность, п.п. |"),
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for speed in cfg["speed_fractions"]:
        fits = clocks[f"base_v{speed:g}"]["fits"]
        fit, first, second = (fits[name] for name in ("full", "first", "second"))
        lines.append(f"| {speed:g} | {fit['beta']:.6f} | {fit['ratio_center']:.7f} "
                     f"| {first['beta']:.6f} / {second['beta']:.6f} "
                     f"| {first['slow_center_pct']:.5f} / {second['slow_center_pct']:.5f} "
                     f"| {fit['slow_center_pct']:.5f} | {fit['theory_slow_pct']:.5f} "
                     f"| {fit['excess_slow_pct']:+.5f} |")
    rest_rates = [clocks[f"{level}_v0"]["fits"]["full"]["omega_center"] for level in E6_CASES]
    lines += ["",
              f"Частота покоя в полном окне составляет {rest_rates[0]:.7f} на базовой сетке, "
              f"{rest_rates[1]:.7f} при половинном шаге времени и {rest_rates[2]:.7f} "
              "на мелкой сетке в радианах за единицу модельного времени.",
              "",
              "В таблице ниже разброс по окнам и методам берётся на базовой сетке. "
              "Разброс по разрешению берётся как разность максимума и минимума при одном "
              "начальном бусте. Измеренные скорости при этом немного различаются. Последний "
              "столбец учитывает это, вычитая прогноз для своей измеренной скорости.",
              "",
              ("| Начальное v/c₀ | Окна, п.п. | Два метода, п.п. | Разрешение, п.п. | "
               "Разрешение после вычитания прогноза, п.п. |"),
              "|---:|---:|---:|---:|---:|"]
    for speed in speed_labels:
        read = clocks[f"base_v{speed:g}"]["reading_spread"]
        lines.append(f"| {speed:g} | {read['rate_windows_pct']:.5f} | {read['readout_pct']:.5f} "
                     f"| {read['resolution_pct']:.5f} | {read['resolution_theory_deviation_pct']:.5f} |")
    lattice = base_clock["lattice_phase"]
    lattice_fine = fine_clock["lattice_phase"]
    lines.extend([
        "",
        ("На основном графике планки показывают сумму разбросов по временному окну и методу. "
         "Разрешения показаны отдельными точками. На вставке вычтен прогноз "
         "√(1 − v²/c₀²) при измеренной скорости. При одном начальном бусте разброс замедления "
         "между разрешениями больше отклонения от кривой, поскольку меняется измеренная скорость. "
         "После вычитания прогноза при своей измеренной скорости положительное отклонение "
         "превышает разброс отклонения между разрешениями для всех четырёх ненулевых "
         "начальных скоростей. Это результат для данных решёток. На мелкой сетке отклонение "
         "меньше, чем на обеих грубых, поэтому предел при a → 0 по этим точкам "
         "не установлен. [График частот](E7_clock_rate.png)"),
        "",
        (f"При начальном бусте 0,148 c₀ зеркальный пуск дал vₓ = {mirror['vx']:+.8f} и "
         f"то же замедление с разностью {mirror['slow_center_pct']-primary_fit['slow_center_pct']:+.2g} "
         f"п.п. Поворот на 30° дал скорость {check_angle['beta']:.8f} c₀ и изменил "
         f"замедление на {check_angle['slow_center_pct']-primary_fit['slow_center_pct']:+.3g} п.п. "
         "Для проверки ошибки при пересечении гексов к остаткам фазы подгоняли синусы и "
         "косинусы от развёрнутых осевых координат q, r и q + r. При 0,148 c₀ размах "
         f"привязанной к ячейкам компоненты фазы центра составляет "
         f"{lattice['center']['lattice_peak_to_peak']:.2g} рад на базовой и "
         f"{lattice_fine['center']['lattice_peak_to_peak']:.2g} рад на мелкой сетке. "
         f"Учёт гармоник изменяет наклон на базовой сетке на "
         f"{lattice['center']['lattice_slope_change']:+.2g} рад за единицу времени. "
         "Значения для обоих методов и всех скоростей есть в JSON."),
        "",
        (f"Во всех прогонах ядро сохранялось. Максимальная потеря энергии из движущегося "
         f"радиуса 18 составила {max_near_loss:.3%} от начальной энергии внутри этого радиуса. "
         f"Наибольший относительный дрейф полной энергии равен {max_e_drift:.2g}, "
         f"абсолютный дрейф полного заряда равен {max_q_drift:.2g}. По максимальной "
         "групповой скорости линейного массивного излучения и измеренной скорости ядра "
         f"наиболее ранний возврат выраженной огибающей ожидается около t = {min_wrap:.0f} "
         "или позже. Предел трафарета допускает более ранние слабые сигналы. "
         "Оценка и ряды для каждого опыта сохранены. [Сводка](summary.json)"),
        "",
        "## Вычитание движения из E6",
        "",
        (f"Во всех трёх сравнениях использовано одно сохранённое окно E6 от t = {late[0]:g} "
         f"до {late[-1]:g}. Скорость вдоль сохранённой траектории получают локальной "
         f"квадратичной подгонкой обеих координат на отрезке шириной {cfg['e6_speed_windows'][1]:g} "
         "единиц времени. "
         "Частоту свободного сгустка интерполируют по квадрату измеренной скорости "
         "между точками E7 той же сетки кубическим интерполянтом PCHIP. Интеграл "
         "разности с частотой покоя даёт ожидаемое фазовое отставание. Все скорости "
         "лежат внутри калибровки. График начинает измеренную фазу, прогноз и их "
         "разность с общего нуля. [Сравнение](E7_E6_comparison.png)"),
        "",
        ("| Сетка | Скорость E6, мин. / макс. | Накоплено E6, рад | Движение, рад "
         "| Остаток по концам, рад | Тренд E6, рад | Тренд движения, рад "
         "| Тренд остатка, рад | Чувствительность тренда, рад |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, case in comparison.items():
        end, trend = case["endpoint"], case["trend"]
        lines.append(f"| {LEVELS[name][0]} | {case['speed_min']:.4f} / {case['speed_max']:.4f} "
                     f"| {end['observed']:+.3f} | {end['motion']:+.3f} | {end['residual']:+.3f} "
                     f"| {trend['observed']:+.3f} | {trend['motion']:+.3f} | {trend['residual']:+.3f} "
                     f"| {case['uncertainty']['envelope']:.3f} |")
    base_unc = e6["uncertainty"]
    fine_unc = fine_e6["uncertainty"]
    end_sensitivity = max(c["endpoint"].get("calibration_spread", 0)
                          + c["endpoint"].get("speed_filter_spread", 0)
                          for c in comparison.values())
    extra = (f"Смена способа калибровки и сглаживания скорости меняет остаток по концам "
             f"не более чем на {end_sensitivity:.3g} рад в рамках одной сетки. "
             if end_sensitivity else "")
    lines.extend([
        "",
        ("Тренды в таблице получены умножением наклонов на длительность окна. Они уменьшают "
         "вклад фазовых колебаний в крайних отсчётах. Остаток по концам измеряет "
         "накопленную разницу для этих конкретных моментов. Он сохраняет знак на всех сетках "
         f"при разбросе {np.ptp(end_spreads):.3f} рад. " + extra +
         "Полная фаза, накопленная с момента удара и до начала окна, в расчёт не входит."),
        "",
        (f"У тренда остатка разброс между разрешениями составляет {np.ptp(spreads):.3f} рад. "
         f"На базовой сетке смена метода и окна калибровки, а также интерполяции даёт "
         f"{base_unc['calibration']:.2g} рад. Изменение ширины и степени подгонки "
         f"скорости даёт {base_unc['speed_filter']:.2g} рад. Изменение границ "
         f"окна E6, включая его половины, даёт {base_unc['E6_windows']:.3f} рад на базовой "
         f"и {fine_unc['E6_windows']:.3f} рад на мелкой сетке. Изменение окна "
         "пересчитано на длительность полного интервала. "
         "Чувствительность указана как сумма максимальных изменений по этим проверкам"
         + (", включая разницу частот покоя E6 и E7. " if "rest_rate" in base_unc else ". ")
         + "Это численная проверка чувствительности без статистического доверительного интервала. "
         "На мелкой сетке колебания остатка допускают как дополнительное отставание, так "
         "и ход с частотой свободного сгустка после усреднения. Данные разрешают остаток "
         "между заданными концами и оставляют открытым вопрос о постоянном изменении частоты."),
        "",
        "## Воспроизведение",
        "",
        "Выполните из корня рабочей папки или распакованного архива.",
        "",
        "```sh",
        "python3 -m pip install -r requirements.txt",
        "python3 run_e7.py",
        "```",
        "",
        ("Архив включает исходные траектории E6 и их контрольные суммы. В `E7_rates.csv` "
         "есть частоты и скорости по полному окну, половинам и четвертям. Файлы "
         "`E6_comparison_*.csv` содержат фазовые ряды сравнения. Отдельные CSV прогонов "
         "содержат обе фазы, центр, пространственный градиент и энергию. Сводка включает "
         f"все 17 прогонов. Расчёт и обработка заняли {summary['elapsed_seconds']:.1f} с."),
    ])
    return "\n".join(lines) + "\n"
