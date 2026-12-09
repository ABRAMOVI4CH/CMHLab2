"""Reproduce laboratory 2 tables, histories, figures and the written report."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from decimal import Decimal, localcontext
from math import log, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from methods import (TooManyNodes, brent_search, dichotomy, fibonacci_search,
                     golden_section, grid_search)

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
LEFT, RIGHT = -2.0, 2.0
C, R = 0.37, 0.4
METHODS = (("Сетка", grid_search), ("Дихотомия", dichotomy),
           ("Золотое сечение", golden_section), ("Фибоначчи", fibonacci_search))
FUNCTIONS = {
    "f1": (lambda x: x, -2.0, (-2.0, -2.0), "строго возрастает"),
    "f2": (lambda x: -x, -2.0, (2.0, 2.0), "строго убывает"),
    "f3": (lambda x: (x-C)**2, 0.0, (C,C), "убывает, затем возрастает"),
    "f4": (lambda x: abs(x-C), 0.0, (C,C), "убывает, затем возрастает"),
    "f5": (lambda x: (x-C)**4, 0.0, (C,C), "убывает, затем возрастает"),
    "f6": (lambda x: max(abs(x-C)-R, 0.0)**2, 0.0, (C-R,C+R), "убывает, плато, возрастает"),
}


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(map(str, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str,row)) + " |" for row in rows)])


def fmt(value):
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def errors(result, optimum, minimizers):
    lo, hi = minimizers
    ex = max(lo-result.x, 0.0, result.x-hi)
    ef = max(result.fx-optimum, 0.0)
    return ex, ef


def record(name, method_name, setting, result, optimum, minimizers):
    ex, ef = errors(result,optimum,minimizers)
    return {"function":name,"method":method_name,"setting":setting,
            "Nf":result.nf,"L":result.length,"x":result.x,
            "Ex":ex,"Ef":ef,"reason":result.reason}


def table_rows(records, include_setting=True):
    short={"Сетка":"Сетка","Дихотомия":"Дих.",
           "Золотое сечение":"ЗС","Фибоначчи":"Фиб."}
    stop={"accuracy":"точн.","budget":"бюджет",
          "rounding":"округл.","limit":"лимит"}
    rows=[]
    for v in records:
        row=(v["function"],short.get(v["method"],v["method"]))
        if include_setting:
            row+=(fmt(v["setting"]),)
        row+=(v["Nf"],fmt(v["L"]),fmt(v["x"]),fmt(v["Ex"]),
              fmt(v["Ef"]),stop.get(v["reason"],v["reason"]))
        rows.append(row)
    return rows


def write_csv(name, records):
    with (ROOT/name).open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def plot_functions():
    fig,axes=plt.subplots(2,3,figsize=(11,6.6))
    for ax,(name,(f,_,minimizers,_)) in zip(axes.flat,FUNCTIONS.items()):
        xs=[LEFT+4*i/800 for i in range(801)]
        ax.plot(xs,[f(x) for x in xs],color="#1765B3")
        ax.axvspan(*minimizers,color="#E5B85C",alpha=.35)
        ax.set(title=name,xlabel="x",ylabel="f(x)")
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIGURES/"functions.png",dpi=170)
    plt.close(fig)


def plot_contraction():
    f=FUNCTIONS["f3"][0]
    results={
        "Дихотомия, δ=0,01":dichotomy(f,-2,2,epsilon=.011,delta=.01),
        "Золотое сечение":golden_section(f,-2,2,epsilon=1e-6),
        "Фибоначчи":fibonacci_search(f,-2,2,epsilon=1e-6),
    }
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.2))
    for (name,result),color in zip(results.items(),("#1765B3","#D47B10","#2D8A5E")):
        lengths=[h["b"]-h["a"] for h in result.history if h["step"]!="finish"]
        ratios=[lengths[i+1]/lengths[i] for i in range(len(lengths)-1)]
        ax1.semilogy(range(len(lengths)),lengths,"o-",ms=2,color=color,label=name)
        ax2.plot(range(len(ratios)),ratios,"o-",ms=2,color=color,label=name)
    ax1.set(xlabel="Итерация k",ylabel="Длина Lₖ")
    ax2.set(xlabel="Итерация k",ylabel="Lₖ₊₁ / Lₖ")
    for ax in (ax1,ax2):
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/"contraction.png",dpi=170)
    plt.close(fig)
    return results


def plot_accuracy_cost(records):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    colors={"Сетка":"#1765B3","Дихотомия":"#D47B10",
            "Золотое сечение":"#2D8A5E","Фибоначчи":"#A23F45"}
    for ax,name in zip(axes,("f3","f6")):
        for method,color in colors.items():
            values=[v for v in records if v["function"]==name and v["method"]==method
                    and v["reason"]!="node_limit"]
            ax.loglog([float(v["setting"]) for v in values],
                      [v["Nf"] for v in values],"o-",color=color,label=method)
        ax.set(title=name,xlabel="Требуемая εₓ",ylabel="Nf")
        ax.grid(alpha=.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/"accuracy_cost.png",dpi=170)
    plt.close(fig)


def plot_length_cost(records):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    colors={"Сетка":"#1765B3","Дихотомия":"#D47B10",
            "Золотое сечение":"#2D8A5E","Фибоначчи":"#A23F45"}
    for ax,name in zip(axes,("f3","f6")):
        for method,color in colors.items():
            values=[v for v in records if v["function"]==name and v["method"]==method
                    and v["reason"]!="node_limit"]
            ax.loglog([v["L"] for v in values], [v["Nf"] for v in values],
                      "o-",color=color,label=method)
        ax.set(title=name,xlabel="Итоговая длина L",ylabel="Nf")
        ax.grid(alpha=.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/"length_cost.png",dpi=170)
    plt.close(fig)


def plot_budget_cost(records):
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    styles=((-0.6,"o","-","#1765B3"),(-0.2,"s","--","#D47B10"),
            (0.2,"^",":","#2D8A5E"),(0.6,"D","-.","#A23F45"))
    for row,name in enumerate(("f3","f6")):
        for col,metric in enumerate(("Ex","Ef")):
            ax=axes[row,col]
            for (method,_),(offset,marker,linestyle,color) in zip(METHODS,styles):
                values=[v for v in records if v["function"]==name and v["method"]==method]
                ax.plot([v["setting"]+offset for v in values],
                        [v[metric] for v in values],marker=marker,
                        linestyle=linestyle,linewidth=1.3,markersize=5,
                        color=color,label=method)
            math_metric = r"$E_x$" if metric == "Ex" else r"$E_f$"
            ax.set(title=f"{name}: {math_metric}",xlabel="Бюджет N",
                   ylabel=math_metric)
            ax.set_xticks((10,20,40))
            ax.grid(alpha=.3)
    axes[0,1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES/"budget_errors.png",dpi=170)
    plt.close(fig)


def g(x):
    return min((x-1.2)**2,(x+.8)**2+.15)


def plot_g(results,a,b,suffix):
    xs=[a+(b-a)*i/800 for i in range(801)]
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4))
    ax1.plot(xs,[g(x) for x in xs],color="#1765B3")
    ax1.scatter([1.2],[0],color="#A23F45",label="глобальный минимум")
    ax1.set(xlabel="x",ylabel="g(x)")
    ax1.grid(alpha=.3)
    ax1.legend(fontsize=8)
    for name,color in (("Дихотомия","#D47B10"),
                       ("Золотое сечение","#2D8A5E"),
                       ("Фибоначчи","#A23F45")):
        result=results[name]
        for k,h in enumerate(result.history[1:-1],1):
            ax2.plot([h["a"],h["b"]],[k,k],color=color,lw=2)
        ax2.plot([],[],color=color,lw=2,label=name)
    ax2.axvline(1.2,color="black",ls="--",lw=1,label="x*=1,2")
    ax2.set(xlabel="x",ylabel="Итерация",title="История интервалов")
    ax2.invert_yaxis()
    ax2.grid(alpha=.3)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES/f"g_{suffix}.png",dpi=170)
    plt.close(fig)


def plot_brent(results):
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    for ax,name in zip(axes,("f3","f4","f5")):
        for epsilon,color in ((1e-4,"#1765B3"),(1e-6,"#D47B10")):
            result=results[name,epsilon]
            ax.plot(range(len(result.history)-1),
                    [h["b"]-h["a"] for h in result.history[:-1]],
                    "o-",ms=2,color=color,label=f"ε={epsilon:g}")
            for k,h in enumerate(result.history[1:-1],1):
                if h["step"]=="parabolic": ax.scatter(k,h["b"]-h["a"],s=22,
                                                       facecolors="none",edgecolors="black")
        ax.set(title=name,xlabel="Итерация",yscale="log")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Длина интервала")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/"brent_steps.png",dpi=170)
    plt.close(fig)


def main():
    plot_functions()
    histories=[]
    def save_history(category, label, result):
        histories.append({"category":category,"label":label,
                          "reason":result.reason,"nf":result.nf,
                          "history":result.history})
    report=["# Лабораторная работа 2", "",
            "Исходный код: https://github.com/ABRAMOVI4CH/CMHLab2", "",
            "## Цель и определения", "",
            "Исследуется поиск минимума без производной на отрезке. "
            "Все методы самостоятельно реализованы в `methods.py`. "
            "Обращения к функции считаются с кэшированием: сначала обе границы, "
            "в конце середина итогового интервала. Эта последняя проверка "
            "входит в бюджет. Положено Lₖ=bₖ−aₖ; точность по x заявляется "
            "только если Lₖ≤2εₓ.", "",
            "$$ f^*=\\min_{x\\in[a,b]}f(x),\\qquad X^*=\\{x\\in[a,b]:f(x)=f^*\\} $$", "",
            "$$ E_x=\\inf_{x\\in X^*}|\\hat x-x|,\\qquad E_f=f(\\hat x)-f^* $$", "",
            "## Свойства унимодальной функции", "",
            "Пусть a<c<d<b. Если f(c)<f(d), минимум не может лежать "
            "только правее d: на возрастающем участке значения там ещё больше, "
            "а при пересечении плато или убывающего участка минимум уже есть "
            "левее d. Значит [a,d] содержит минимум. Симметрично, "
            "f(c)>f(d) даёт [c,b]. При равенстве на разных сторонах минимума "
            "минимум между c и d; если обе точки на плато, там тоже есть минимум. "
            "Эти выводы обосновывают правило f(c)≤f(d) → [a,d].", "",
            "У строго возрастающей функции минимум в a, у строго убывающей — в b. "
            "Если текущий интервал длины L содержит хотя бы один x*∈X*, "
            "то расстояние от его середины до этого x* не больше L/2, "
            "следовательно E_x≤L/2. Например, для (x−c)⁴ значение E_f="
            "(10⁻²)⁴=10⁻⁸ при E_x=10⁻²: малая ошибка по значению не "
            "означает столь же малую ошибку по точке. Без унимодальности "
            "интервал может потерять глобальный минимум, поэтому малая "
            "длина сама по себе гарантии не даёт.", "",
            "## Реализация методов и сокращение интервала", "",
            "Сетка выбирает лучший узел и два соседних как границы "
            "неопределённости; при граничном лучшем узле берётся один сосед. "
            "Дихотомия использует c=(a+b)/2−δ и d=(a+b)/2+δ. "
            "Золотое сечение повторно использует одну пробную точку. "
            "Фибоначчи выбирает первый Fₙ≥L₀/εₓ; перед последним шагом "
            "совпадающие точки раздвигаются через `nextafter`. Все четыре "
            "метода сохраняют историю границ и проб.", "",
            "$$ L_{k+1}=L_k/2+\\delta,\\qquad L_k=2\\delta+(L_0-2\\delta)2^{-k} $$", "",
            "При фиксированном δ>0 отношение соседних длин дихотомии "
            "стремится к 1, поскольку длина стремится к 2δ. В начале "
            "отношение ближе к 1/2. Золотое сечение имеет постоянное "
            "отношение φ=(√5−1)/2≈0,618. Для Фибоначчи очередное "
            "отношение Fₘ₋₁/Fₘ стремится к φ; финальный шаг с близкими "
            "точками даёт примерно 1/2. Отклонения на графике обусловлены "
            "конечной длиной последовательности, δ и округлением.", "",
            "$$ \\lim_{m\\to\\infty}F_{m-1}/F_m=(\\sqrt5-1)/2 $$", ""]
    contraction=plot_contraction()
    for name,result in contraction.items():
        save_history("contraction",name,result)
    report += ["![Сокращение интервала](figures/contraction.png)", "",
               "На графике дихотомия использует фиксированное δ=0,01; "
               "золотое сечение и Фибоначчи показаны до εₓ=10⁻⁶.", "",
               "## Сравнение функций при заданной точности", "",
               "На [−2,2] взяты c=0,37 и r=0,4. Для плато "
               "X*=[c−r,c+r]=[−0,03;0,77], а "
               "E_x=max(c−r−x̂,0,x̂−c−r). Эталоны и монотонность "
               "получаются из неотрицательности квадратов, четвёртой "
               "степени и модуля; производные не нужны.", "",
               md_table(("Функция","f*","X*","Характер"),[
                   ("f1=x","−2","{−2}",FUNCTIONS["f1"][3]),
                   ("f2=−x","−2","{2}",FUNCTIONS["f2"][3]),
                   ("f3=(x−c)²","0","{c}",FUNCTIONS["f3"][3]),
                   ("f4=\\|x−c\\|","0","{c}",FUNCTIONS["f4"][3]),
                   ("f5=(x−c)⁴","0","{c}",FUNCTIONS["f5"][3]),
                   ("f6=max(\\|x−c\\|−r,0)²","0","[c−r,c+r]",FUNCTIONS["f6"][3]),
               ]),""]
    accuracy_records=[]
    for name,(function,optimum,minimizers,_) in FUNCTIONS.items():
        for epsilon in (1e-2,1e-4,1e-6):
            for method_name,method in METHODS:
                try:
                    result=method(function,LEFT,RIGHT,epsilon=epsilon)
                    save_history("accuracy",f"{name}:{method_name}:{epsilon}",result)
                    accuracy_records.append(record(name,method_name,epsilon,result,optimum,minimizers))
                except TooManyNodes as error:
                    accuracy_records.append({"function":name,"method":method_name,
                        "setting":epsilon,"Nf":error.nodes,"L":"—","x":"—",
                        "Ex":"—","Ef":"—","reason":"node_limit"})
    write_csv("accuracy.csv",accuracy_records)
    selected=[v for v in accuracy_records if v["setting"]==1e-4]
    report += ["В таблице показан срез для εₓ=10⁻⁴; все 72 запуска "
               "с εₓ∈{10⁻²,10⁻⁴,10⁻⁶} приведены в `accuracy.csv`. "
               "Для сетки при εₓ=10⁻⁶ требуется 4 000 001 узел; "
               "он отмечен превышением лимита 10⁵, без огрубления шага.", "",
               md_table(("f","Метод","Nf","L","x̂","E_x","E_f","Стоп"),
                        table_rows(selected,False)),"",
               "Для постоянной функции f₀=1 все точки являются минимумами, "
               "поэтому E_x=E_f=0 при любом возвращённом x̂. "
               "Для (x−2)² минимум на правой границе; оба случая "
               "проверены отдельно при εₓ=10⁻⁴.", ""]
    extra=[]
    for name,function,optimum,mins in (("f0",lambda x:1.0,1.0,(-2,2)),
                                        ("boundary",lambda x:(x-2)**2,0.0,(2,2))):
        for method_name,method in METHODS:
            result=method(function,-2,2,epsilon=1e-4)
            save_history("edge",f"{name}:{method_name}",result)
            extra.append(record(name,method_name,1e-4,result,optimum,mins))
    write_csv("edge_cases.csv",extra)
    report += [md_table(("f","Метод","Nf","L","x̂","E_x","E_f","Стоп"),
                        table_rows(extra,False)),"", "![Стоимость точности](figures/accuracy_cost.png)", ""]
    plot_accuracy_cost(accuracy_records)
    plot_length_cost(accuracy_records)
    report += ["## Сравнение при заданном бюджете", "",
               "Для всех методов зарезервированы два вычисления на концах "
               "и одно на итоговую середину. Внутренние шаги получают "
               "не более N−3 новых значений. Сетка использует "
               "максимально допустимое число узлов.", ""]
    budget_records=[]
    for name in ("f3","f6"):
        function,optimum,minimizers,_=FUNCTIONS[name]
        for budget in (10,20,40):
            for method_name,method in METHODS:
                result=method(function,LEFT,RIGHT,budget=budget)
                save_history("budget",f"{name}:{method_name}:{budget}",result)
                budget_records.append(record(name,method_name,budget,result,optimum,minimizers))
    write_csv("budget.csv",budget_records)
    report += [md_table(("f","Мет.","Бюдж.","Nf","L","x̂","E_x","E_f","Стоп"),
                        table_rows(budget_records)),"",
               "На рисунке точки разных методов слегка сдвинуты по горизонтали "
               "для видимости совпадающих нулевых ошибок; точные Nf указаны "
               "в таблице.", "", "![Ошибки при бюджете](figures/budget_errors.png)", ""]
    plot_budget_cost(budget_records)
    report += ["Одинаковое число итераций не означает одинаковые затраты: "
               "дихотомия обычно требует два новых значения, золотое сечение "
               "и Фибоначчи — одно. Лучший метод по E_x может отличаться "
               "от лучшего по E_f, особенно у плоской f5 и на плато f6. "
               "При известном бюджете Фибоначчи выбирает длину расписания "
               "заранее. Для f6 проверка точки ведётся относительно всего "
               "отрезка минимумов, а не только центра c.", "",
               "## Нарушение унимодальности", "",
               "Для g(x)=min{(x−1,2)²;(x+0,8)²+0,15} на [−2,2] "
               "глобальный минимум равен 0 при x=1,2, а левый локальный "
               "минимум равен 0,15 при x=−0,8. Ветви равны при x=0,1625; "
               "между впадинами возникает подъём, нарушающий унимодальность. "
               "На [0,5;2] активна только правая парабола, и функция "
               "унимодальна с тем же глобальным минимумом.", ""]
    g_records=[]
    for a,b,suffix in ((-2,2,"full"),(.5,2,"restricted")):
        results={}
        for method_name,method in METHODS:
            result=method(g,a,b,epsilon=1e-4)
            save_history("nonunimodal",f"{suffix}:{method_name}",result)
            results[method_name]=result
            data=record(f"g[{a:g},{b:g}]",method_name,1e-4,result,0.0,(1.2,1.2))
            excluded=next(((k,h) for k,h in enumerate(result.history[1:-1],1)
                           if not h["a"]<=1.2<=h["b"]),None)
            data["first_excluded"]=(excluded[0] if excluded else "—")
            data["comparison"]=(f"f(c)={fmt(excluded[1].get('fc',0))}, "
                                f"f(d)={fmt(excluded[1].get('fd',0))}"
                                if excluded and excluded[1].get("fd") is not None else "—")
            g_records.append(data)
        plot_g(results,a,b,suffix)
    write_csv("nonunimodal.csv",g_records)
    short_method={"Сетка":"Сетка","Дихотомия":"Дих.",
                  "Золотое сечение":"ЗС","Фибоначчи":"Фиб."}
    report += [md_table(("Отрезок","Мет.","Nf","L","x̂","E_x","E_f","Искл. на шаге"),[
        (v["function"],short_method[v["method"]],v["Nf"],fmt(v["L"]),fmt(v["x"]),
         fmt(v["Ex"]),fmt(v["Ef"]),v["first_excluded"]) for v in g_records]),"",
         "Для последовательных методов на полном отрезке глобальный "
         "минимум исключён уже первым сокращением; конкретные сравнения "
         "сохранены в `nonunimodal.csv`. Малая итоговая L не мешает "
         "получить E_x≈2 и E_f≈0,15. На [0,5;2] минимум остаётся "
         "в интервалах. Удачный отдельный запуск на неунимодальной "
         "функции не доказывает общую применимость метода.", "",
         "![Неунимодальная функция и интервалы](figures/g_full.png)", "",
         "## Масштабирование значений функции", "",
         "При A>0 знак разности Af(x)+B−[Af(y)+B] совпадает со знаком "
         "f(x)−f(y). Поэтому в точной арифметике сохраняются порядок, "
         "множество минимумов и все сравнения при фиксированном правиле "
         "равенства. В машинной арифметике слагаемое B может поглотить "
         "малую разность.", ""]
    scaling=[]
    reference={}
    for name in ("f3","f5"):
        f=FUNCTIONS[name][0]
        reference[name]=golden_section(f,-2,2,epsilon=1e-6)
        save_history("scaling",f"{name}:baseline",reference[name])
        for A in (1e-12,1.0,1e12):
            for B in (0.0,1e16):
                transformed=lambda x,A=A,B=B,f=f:A*f(x)+B
                result=golden_section(transformed,-2,2,epsilon=1e-6)
                save_history("scaling",f"{name}:{A}:{B}",result)
                comparisons=[h.get("fc",0)<=h.get("fd",0) for h in result.history[1:-1]]
                baseline=[h.get("fc",0)<=h.get("fd",0) for h in reference[name].history[1:-1]]
                first_diff=next((i+1 for i,(u,v) in enumerate(zip(comparisons,baseline)) if u!=v),"—")
                scaling.append({"f":name,"A":A,"B":B,"x":result.x,"L":result.length,
                                "Nf":result.nf,"Ex":abs(result.x-C),
                                "Ef_original":f(result.x),"first_changed_comparison":first_diff,
                                "reason":result.reason})
    write_csv("scaling.csv",scaling)
    report += [md_table(("f","A","B","x̂","L","Nf","E_x","E_f исх.","Изм. сравнение"),[
        (v["f"],fmt(v["A"]),fmt(v["B"]),fmt(v["x"]),fmt(v["L"]),v["Nf"],
         fmt(v["Ex"]),fmt(v["Ef_original"]),v["first_changed_comparison"])
        for v in scaling]),"",
        "Ошибка по значению вычислена на исходной функции: вычитание "
        "двух величин порядка 10¹⁶ может потерять малую разность. "
        "Для A=10⁻¹², B=10¹⁶ в `float` близкие значения сливаются "
        "в одно число. Проверка с `Decimal` (80 знаков) для x=0 и x=0,1:", ""]
    with localcontext() as context:
        context.prec=80
        x0,x1=Decimal("0"),Decimal("0.1")
        cd=Decimal("0.37")
        Ad,Bd=Decimal("1e-12"),Decimal("1e16")
        d0=Ad*(x0-cd)**2+Bd
        d1=Ad*(x1-cd)**2+Bd
    report += [f"Точная разность для f3 равна {d0-d1}; "
               f"в `float` разность равна "
               f"{(1e-12*(0-C)**2+1e16)-(1e-12*(.1-C)**2+1e16)}. "
               "Это эффект округления, а не нарушение математической инвариантности.", "",
               "## Метод Брента", "",
               "Парабола через три различные точки получается из "
               "интерполяции; после выделения полного квадрата вершина:", "",
               "$$ u=x-\\frac{(x-v)q-(x-w)r}{2(q-r)},\\quad "
               "q=(x-v)(f(x)-f(w)),\\quad r=(x-w)(f(x)-f(v)) $$", "",
               "Шаг принимается, если вершина конечна, лежит строго "
               "внутри интервала, удалена от уже проверенных точек и "
               "меньше половины предыдущего шага. Иначе используется "
               "золотое сечение. Каждый принятый шаг записан как "
               "`parabolic` или `golden`. Фактический критерий остановки "
               "здесь тот же L≤2εₓ, поэтому гарантия по E_x сохраняется "
               "при унимодальности; Брент может не быть быстрее по Nf, "
               "когда требуется именно короткий интервал.", ""]
    brent_records=[]
    brent_results={}
    for name in ("f3","f4","f5"):
        function,optimum,minimizers,_=FUNCTIONS[name]
        for epsilon in (1e-4,1e-6):
            result=brent_search(function,-2,2,epsilon=epsilon)
            save_history("brent",f"{name}:{epsilon}",result)
            brent_results[name,epsilon]=result
            baseline=golden_section(function,-2,2,epsilon=epsilon)
            save_history("brent_baseline",f"{name}:{epsilon}",baseline)
            brent_records.append({**record(name,"Брент",epsilon,result,optimum,minimizers),
                                  "Nf_golden":baseline.nf,
                                  "parabolic_steps":sum(h["step"]=="parabolic" for h in result.history)})
    write_csv("brent.csv",brent_records)
    report += [md_table(("f","εₓ","Nf Бр.","Nf ЗС","L","E_x","E_f","Параб.","Стоп"),[
        (v["function"],fmt(v["setting"]),v["Nf"],v["Nf_golden"],fmt(v["L"]),
         fmt(v["Ex"]),fmt(v["Ef"]),v["parabolic_steps"],v["reason"])
        for v in brent_records]),"", "![История метода Брента](figures/brent_steps.png)", "",
        "## Вывод", "",
        "При εₓ=10⁻⁴ на f3 все методы достигли заданной точности, "
        "но сетка потребовала 40 002 вычисления против 24 у метода "
        "Фибоначчи. На f5 при εₓ=10⁻⁶ метод Брента использовал "
        "15 вычислений против 35 у золотого сечения.", "",
        "Гарантия E_x≤L/2 действует, пока итоговый интервал содержит "
        "минимум унимодальной функции. Для неунимодальной g "
        "последовательные методы исключили глобальный минимум первым "
        "шагом и пришли к локальному: E_x≈2, E_f≈0,15.", "",
        "Положительное масштабирование сохраняет сравнения в точной "
        "арифметике, но в `float` при A=10⁻¹² и B=10¹⁶ они меняются "
        "из-за округления. Поэтому результаты поиска зависят и от "
        "предпосылок о функции, и от численной точности.", ""]
    plot_brent(brent_results)
    with gzip.open(ROOT/"histories.json.gz","wt",encoding="utf-8") as handle:
        json.dump(histories,handle,ensure_ascii=False,separators=(",",":"))
    (ROOT/"report.md").write_text("\n".join(report).replace("—", "-"),encoding="utf-8")
    print("Wrote",ROOT/"report.md")


if __name__=="__main__":
    main()
