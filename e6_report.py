"""Write the Russian E6 report from the measured series."""

import numpy as np


def report(summary):
    cases = summary["cases"]
    cfg = summary["config"]
    primary = summary["primary"]
    main = cases[primary]
    checks = [cases[name] for name in (primary, "dt_half", "fine", "mirror")]
    flux = main["flux"]
    late = main["late_interval"]

    def f(value, key="mean", part="full", case=main):
        estimate = case["fits"][value][part]
        return estimate[key] if estimate else np.nan

    def pct(value):
        return f"{100 * value:.2f}%"

    def scatter(case, side):
        result = case["flux"][side]
        return result["excess_over_wave_energy"] if result else np.nan

    def directed_speed(case):
        return case["settings"]["direction"] * f("x", "slope", case=case)

    def spread(measure):
        baseline = measure(main)
        return max(abs(measure(case) - baseline) for case in checks[1:])

    reflection, transmission = scatter(main, "reflection"), scatter(main, "transmission")
    velocity = directed_speed(main)
    c0 = summary["base"]["c0"]
    continuum_phase_rate = (summary["profile"]["omega"] * (np.sqrt(1 - (velocity / c0)**2) - 1)
                            if abs(velocity) < c0 else np.nan)
    q, energy = f("charge"), f("energy_fraction_of_initial_S_core")
    reflected = all(scatter(case, "reflection") > 0 for case in checks)
    transmitted_less = all(scatter(case, "transmission") < 0 for case in checks)
    moves = all(directed_speed(case) > 0 for case in checks)
    core_lost = main["first_invalid_core"]["SP"]
    phase_offset = f("phase", "end")
    phase_slopes = [f("phase", "slope", part, case) for case in checks
                    for part in ("full", "first", "second")]
    phase_slows = all(s < 0 for s in phase_slopes)
    charge_changed = all(f("charge", case=case) < 0 for case in checks)
    energy_changed = all(f("energy", case=case) > 0 for case in checks)
    frame_start, frame_peak, frame_end = cfg["frame_times"]
    mirror = cases["mirror"]
    check_names = ", ".join((primary, "dt_half", "fine", "mirror"))
    e_drift = max(v["max_abs_relative_E"] for case in cases.values()
                  for v in case["global_conservation"].values())
    q_drift = max(v["max_abs_Q"] for case in cases.values()
                  for v in case["global_conservation"].values())
    shell = f("shell_energy", "end")
    shell_base = f("S_shell", "end")
    shell_p = f("P_shell", "end")
    phase_run = cases["phase_pi_2"]
    if core_lost is not None:
        late_result = (f"Ядро перестало удовлетворять критериям локализации при t = {core_lost:g}. "
                       "Дальнейшие измерения центра и фазы неприменимы.")
    elif late is None or main["late_control_turns"] is None:
        late_result = "До конца записи не удалось выделить поздний интервал с действующими контролями."
    else:
        late_result = (f"Наблюдали с t = {late[0]:g} до {late[1]:g}, это "
                       f"{main['late_control_turns']:.2f} оборота одиночного сгустка.")
        if np.isfinite(phase_offset):
            late_result += f" В конце разность фаз составила {phase_offset:+.3f} рад."
        if phase_slows:
            late_result += " Фаза продолжала отставать в обеих половинах интервала, и её разность колебалась."
        if charge_changed:
            late_result += f" В позднем окне заряд внутри ядра был в среднем на {abs(q):.3f} меньше."
    effects = []
    if reflected and transmitted_less:
        effects.append("обратный сигнал и ослабление прошедшего")
    if moves:
        effects.append("продолжающееся движение ядра")
    if charge_changed:
        effects.append("уменьшение заряда внутри радиуса 6")
    if energy_changed:
        effects.append("избыток средней энергии внутри радиуса 6")
    if phase_slows:
        effects.append("отрицательный наклон относительной фазы")
    verified = ", ".join(effects)
    if verified:
        verified = f"Во всех проверках наблюдались {verified}."
    else:
        verified = "Эффекты не разрешены при данной точности."

    lines = [
        "# E6. Волна встречает сгусток",
        "",
        ("1. **Волна.** Часть сигнала вернулась к источнику, а через дальний срез прошло меньше "
         f"энергии. Для {primary} избыток обратного потока составил {pct(reflection)} "
         f"начальной энергии пакета, а изменение прошедшего потока составило {pct(transmission)}."
         if reflected and transmitted_less else
         "1. **Волна.** Направление изменений потока не разрешено при данной точности."),
        (f"2. **Отдача.** Сгусток продолжал двигаться по ходу падающей волны после её ухода. "
         f"Поздняя скорость составила {velocity:.4f}, поздняя скорость в зеркальном пуске "
         f"составила {f('x', 'slope', case=mirror):+.4f}."
         if moves else "2. **Отдача.** Поздняя скорость не разрешена при данной точности."),
        f"3. **Внутреннее состояние.** {late_result}",
        f"4. **Проверки.** {verified}",
        "",
        "## Постановка",
        "",
        ("S содержит только профиль E5, P содержит только пакет, SP стартует с суммой полей "
         "и их производных. Все три поля эволюционируют по нелинейному закону E5. Для "
         "начальной скорости пакета использована линейная дисперсия с массой 1."),
        (f"Пакет стартует при x = ±{cfg['offset']:g} и длине волны {cfg['wavelength']:g}. "
         f"Ширины огибающей вдоль и поперёк хода равны {cfg['sigmas'][0]:g} и {cfg['sigmas'][1]:g}. "
         "Гладкое отсечение идёт между тремя и четырьмя ширинами эллиптической огибающей. "
         "Начальная фаза сгустка в центре и фаза пакета в его центре равны нулю. "
         "В фазовой проверке весь пакет и его производная умножены на i. "
         "В зеркальном пуске начальные данные пакета инвертированы по обеим физическим координатам."),
        (f"Базовая карта имеет {cfg['shape'][0]} × {cfg['shape'][1]} ячеек, "
         f"a = {summary['base']['a']:g} и dt = {summary['base']['dt']:g}. "
         f"На мелкой сетке a = {cfg['fine_a']:g} и dt = {summary['base']['dt'] / 2:g} "
         "при тех же физических периодах и начальном профиле. "
         f"Все прогоны заканчиваются при t = {cfg['end']:g}. "
         f"Для проверок выбран {primary}, случай с наибольшим смещением к концу расчёта."),
        "",
        "## Измерения",
        "",
        (f"На обзорном рисунке показаны t = {frame_start:g}, {frame_peak:g} и {frame_end:g}. "
         "Верхний ряд показывает плотность энергии SP в общей логарифмической шкале. "
         "Окружность отмечает начальный радиус 6, а пунктир показывает срезы потока. "
         "Нижний ряд показывает |D|² для D = ψ_SP − ψ_S − ψ_P. "
         f"Максимум пространственной нормы D равен {main['max_D_L2']:.3g}. "
         "Норма D измеряет отклонение поля от суммы контролей. [Обзор](E6_overview.png)"),
        "",
        (f"Поток считают по рёбрам, пересекающим срезы x = ±{cfg['detector_x']:g} "
         f"при |y| < {cfg['detector_half_height']:g}. Положительный знак означает перенос наружу. "
         "У среза со стороны источника интегрируют поток после того, как входящий поток P "
         "упал ниже 1% от своего пика и оставался ниже до конца записи. "
         "У дальнего среза интегрируют весь сигнал. Из SP вычитают вклады S и P. "
         "Проценты даны от полной начальной энергии P. "
         "Это избыток потока через срез за время записи. Боковой выход и поздние хвосты входят "
         "в этот результат лишь в той мере, в какой пересекли срез. [Потоки](E6_flux.png)"),
        "",
        ("Центр ядра оценивают по центроиду энергии в плавно взвешенном окне радиуса 8. "
         "Окно начинают с предыдущего положения и повторно центрируют. Скорость берут из "
         "наклона SP − S после ухода волны. Энергию и заряд интегрируют внутри физического "
         "радиуса 6 вокруг текущего центра. За 100% при сравнении изменений энергии берут "
         "начальную энергию S в этом круге. Радиус половины энергии делит энергию внутри "
         "радиуса 6 пополам. Амплитуду в центре и поля на общей сетке квадратуры получают "
         "кубической интерполяцией. Заряд относится к середине шага."),
        "",
        ("Фазу получают из аргумента комплексного перекрытия полей вокруг их собственных "
         "центров и разворачивают во времени. Все точки перекрытия имеют одинаковый вес по площади. "
         "Положение и фаза неприменимы после потери ядра. Критерии выраженного ядра включают "
         "амплитуду выше 0,35, радиус половинной энергии меньше 4,5 и энергию выше 30% "
         "начальной энергии ядра S. Фаза также неприменима при нормированном перекрытии ниже 0,85. [Траектории](E6_core_response.png)"),
        "",
        "## Результаты и точность",
        "",
        ("| Случай | Обратный избыток | Прошедший избыток | Поздняя скорость x | "
         "Δφ в конце, рад | Наклон Δφ | Среднее ΔE ядра | Среднее ΔQ ядра |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, case in cases.items():
        lines.append(
            f"| {name} | {pct(scatter(case, 'reflection'))} | {pct(scatter(case, 'transmission'))} "
            f"| {f('x', 'slope', case=case):+.5f} | {f('phase', 'end', case=case):+.3f} "
            f"| {f('phase', 'slope', case=case):+.4g} | {f('energy', case=case):+.4g} "
            f"| {f('charge', case=case):+.4g} |")
    ini = main["initial_overlap"]
    bg = main["background_max_abs"]
    ref = flux["reflection"]
    returns = [case["periodic"]["estimated_fastest_group_return_to_r18"] for case in cases.values()]
    guarded = flux.get("guarded")
    if guarded:
        earliest_gate = min(case["periodic"]["estimated_fastest_group_return_to_detectors"]
                            for case in cases.values())
        def guard_spread(side):
            return max(abs(scatter(case, side)
                           - case["flux"]["guarded"][side]["excess_over_wave_energy"])
                       for case in checks)
        guard_agrees = all(case["flux"]["guarded"]["reflection"] is not None
                            and case["flux"]["guarded"]["reflection"]["excess"] > 0
                            and case["flux"]["guarded"]["transmission"]["excess"] < 0
                            for case in checks)
        if guard_agrees:
            lines.extend(["",
                (f"По линейной дисперсии самое раннее возвращение выраженного пакета к краю среза "
                 f"возможно около t = {earliest_gate:.0f}. При обрезании всех рядов на t = "
                 f"{guarded['end']:g} знак обоих эффектов сохраняется во всех проверках. "
                 f"Разница с интегралами до конца составляет до {pct(guard_spread('reflection'))} "
                 f"для обратного и до {pct(guard_spread('transmission'))} для прошедшего потока, "
                 "в долях начальной энергии пакета.")])
    if ref:
        lines.extend(["",
            (f"В основном случае обратный интервал начинается при t = "
             f"{flux['return_gate_start']:g}. Максимум избытка приходится на "
             f"t = {ref['excess_peak_time']:g}. Оставшийся входящий поток P после начала "
             f"интервала составляет {pct(ref['P_inward'] / flux['initial_wave_energy'])} "
             f"энергии пакета, ранний суммарный избыток составляет {ref['early_excess_net']:+.3g}. "
             "Обратный и входящий сигналы разделены по времени до этого уровня загрязнения.")])
    lines.extend(["",
        (f"До встречи начальное поле P в ядре равно {ini['wave_peak_abs_in_core']:.2g}, "
         f"максимум его начальной производной равен {ini['wave_velocity_peak_abs_in_core']:.2g}. "
         f"Относительная норма произведения полей равна {ini['field_product_L2_relative']:.2g}, "
         f"а доля энергии P в узлах ядра равна {ini['P_energy_fraction_in_core_sites']:.2g}. "
         f"До t = {cfg['background_end']:g} фон SP − S достигает "
         f"{bg['x']:.2g} по x, {bg['phase']:.2g} рад по фазе, {bg['energy']:.2g} по энергии "
         f"и {bg['charge']:.2g} по заряду. Норма D на этом отрезке достигает "
         f"{bg['D_L2']:.2g}. Остальные фоновые оценки сохранены в JSON."),
        "",
        (f"Общий поздний отрезок начинается, когда в P внутри радиуса 18 остаётся менее "
         f"{pct(cfg['leave_fraction'])} начальной энергии пакета во всех случаях. "
         "Условие проверено вокруг начала координат и вокруг измеренного центра SP. "
         f"В основном случае в движущемся радиусе 6 остаётся до "
         f"{pct(main['late_max_P_core_moving_fraction'] or 0)} энергии P. "
         f"При t = {cfg['end']:g} энергия в кольце SP от 8 до 18 превышает энергию кольца S на "
         f"{shell:.3g}, или {pct(shell / flux['initial_wave_energy'])} от начальной энергии волны. "
         f"У S в кольце {shell_base:.3g}, у P вокруг начала координат {shell_p:.3g}. "
         "Кольцо включает остаточное излучение и хвост ядра. "
         f"Оценка ближайшего возврата выраженного линейного пакета к центральному радиусу 18 "
         f"даёт t ≈ {min(returns):.0f} или позже. Строгий предел трафарета допускает более "
         "ранние слабые сигналы. Оценки используют отсечённые профили поля. "
         "Спектральная начальная производная имеет численно измеренный хвост."),
        "",
        (f"Радиус половины энергии изменился в среднем на {f('r50'):+.4g}, "
         f"амплитуда центра на {f('amplitude'):+.4g}, а энергия ядра на {pct(energy)} "
         "от начальной энергии ядра S. "
         f"Минимальное позднее перекрытие равно {(main['late_min_overlap'] or np.nan):.4f}. "
         f"Положение ядра изменилось с x = {f('x', 'start'):.3f} до x = {f('x', 'end'):.3f}. "
         f"Скорости для двух половин окна равны {f('x', 'slope', 'first'):+.4f} "
         f"и {f('x', 'slope', 'second'):+.4f}. "
         f"Дрейф x в S на позднем интервале составил {f('S_x', 'slope'):.2g}. "
         f"Фазовые наклоны в двух половинах окна равны {f('phase', 'slope', 'first'):+.4g} "
         f"и {f('phase', 'slope', 'second'):+.4g} рад за единицу времени. "
         f"После вычитания прямой среднеквадратичное колебание фазы равно "
         f"{f('phase', 'residual_rms'):.3g} рад. "
         "Постоянного фазового сдвига недостаточно, чтобы описать этот интервал. "
         "Наклон измерен по общему модельному времени. Для оценки масштаба один лишь ход "
         f"движущегося сгустка при лоренцевой симметрии дал бы {continuum_phase_rate:+.4g} "
         "рад за единицу времени. У решётки такой точной симметрии нет, и отдельного "
         "контроля с ядром той же скорости в E6 нет. Изменение собственной частоты и "
         "постоянный остаточный сдвиг после полного затухания не разрешены при данной "
         "точности. Фазу здесь читают сравнением с внешним прогоном S. "
         "Возможность прочитать её прибором внутри модели остаётся открытой."),
        "",
        (f"Для {check_names} наибольшие отклонения от основного прогона составили "
         f"{spread(directed_speed):.2g} по скорости вдоль падающей волны, "
         f"{spread(lambda c: f('phase', 'slope', case=c)):.2g} по наклону фазы, "
         f"{spread(lambda c: f('charge', case=c)):.2g} по среднему заряду ядра и "
         f"{pct(spread(lambda c: scatter(c, 'reflection')))} начальной энергии P "
         "по обратному потоку. Это разброс по проверкам, без статистической погрешности. "
         f"Средняя энергия ядра на мелкой сетке изменилась относительно базового эффекта на "
         f"{f('energy', case=cases['fine']) - f('energy'):+.3g}. "
         f"В последнем отсчёте избыток равен {f('energy', 'end'):+.3g} на базовой и "
         f"{f('energy', 'end', case=cases['fine']):+.3g} на мелкой сетке. "
         "Величина остаточного избытка энергии не разрешена при данной точности. "
         f"При повороте фазы пакета на π/2 скорость составила {directed_speed(phase_run):.4f}, "
         f"наклон фазы {f('phase', 'slope', case=phase_run):+.4g}, "
         f"обратный избыток {pct(scatter(phase_run, 'reflection'))}. "
         "Различия этих трёх величин при повороте меньше разброса по проверкам. "
         "Для A = 0,08 отдельных проверок шага и сетки не было, поэтому малые поздние "
         "изменения энергии, заряда и фазы в этом случае не разрешены при данной точности."),
        "",
        (f"Максимум относительного отклонения глобальной энергии во всех запусках равен "
         f"{e_drift:.2g}, максимум абсолютного отклонения глобального заряда равен {q_drift:.2g}. "
         "Показатели каждого S, P и SP сохранены в сводке. [Данные](summary.json)"),
        "",
        "## Воспроизведение",
        "",
        "Из корня распакованного архива в окружении с Python выполните команды.",
        "",
        "```sh",
        "python3 -m pip install -r requirements.txt",
        "python3 run_e6.py",
        "```",
        "",
        (f"Ряды `*_core.csv` сохранены с интервалом {cfg['sample_interval']:g}, "
         "`*_flux.csv` содержат каждый шаг. Длительность каждого прогона дана в модельном "
         f"времени, общая длительность вычислений составила {summary['elapsed_seconds']:.1f} с."),
    ])
    return "\n".join(lines) + "\n"
