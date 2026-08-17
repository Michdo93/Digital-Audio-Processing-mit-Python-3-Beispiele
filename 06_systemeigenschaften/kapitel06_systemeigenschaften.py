"""
Kapitel 6 - Systemeigenschaften
====================================
Ein System nimmt ein Eingangssignal entgegen und erzeugt daraus ein
Ausgangssignal. Dieses Kapitel demonstriert die wichtigsten
Eigenschaften, mit denen man ein solches System charakterisiert:
statisch/dynamisch, kausal/nichtkausal, linear/nichtlinear,
zeitinvariant/zeitvariant und stabil/instabil.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from dap_utils.testsignal import testsignal_gitarre


# --- Beispielsysteme ---

def system_statisch(x: np.ndarray) -> np.ndarray:
    """y[n] = 2*x[n] - haengt nur vom AKTUELLEN Eingangswert ab."""
    return 2 * x


def system_dynamisch(x: np.ndarray) -> np.ndarray:
    """y[n] = x[n] + x[n-1] - haengt zusaetzlich von einem
    VERGANGENEN Eingangswert ab (braucht "Gedaechtnis")."""
    verschoben = np.concatenate([[0], x[:-1]])
    return x + verschoben


def system_kausal(x: np.ndarray) -> np.ndarray:
    """y[n] = x[n-1] - haengt nur von aktuellen und VERGANGENEN
    Werten ab. Jedes real, in Echtzeit ausfuehrbare System ist
    zwangslaeufig kausal - die Zukunft ist schlicht noch nicht da."""
    return np.concatenate([[0], x[:-1]])


def system_nichtkausal(x: np.ndarray) -> np.ndarray:
    """y[n] = x[n+1] - haengt von einem ZUKUENFTIGEN Wert ab. In
    Echtzeit unmoeglich, aber bei bereits vollstaendig vorliegenden
    Aufnahmen (Offline-Verarbeitung) durchaus praktikabel."""
    return np.concatenate([x[1:], [0]])


def system_linear(x: np.ndarray) -> np.ndarray:
    """y[n] = 3*x[n] - eine reine Skalierung, erfuellt
    Additivitaet und Homogenitaet (siehe Test unten)."""
    return 3 * x


def system_nichtlinear(x: np.ndarray) -> np.ndarray:
    """y[n] = x[n]^2 - eine Quadrierung. Verletzt die Additivitaet:
    (a+b)^2 != a^2 + b^2 im Allgemeinen."""
    return x ** 2


def system_zeitinvariant(x: np.ndarray) -> np.ndarray:
    """y[n] = x[n] + x[n-1] - dieselbe Rechenvorschrift zu jedem
    Zeitpunkt n. Eine Verschiebung des Eingangs verschiebt den
    Ausgang identisch mit."""
    verschoben = np.concatenate([[0], x[:-1]])
    return x + verschoben


def system_zeitvariant(x: np.ndarray) -> np.ndarray:
    """y[n] = n * x[n] - die Rechenvorschrift AENDERT sich mit der
    Zeit n selbst (spaetere Samples werden staerker verstaerkt).
    Eine Verschiebung des Eingangs erzeugt hier KEINE entsprechend
    verschobene Version des urspruenglichen Ausgangs."""
    n = np.arange(len(x))
    return n * x


def system_stabil(x: np.ndarray, a: float = 0.5) -> np.ndarray:
    """Ein einfaches IIR-System (mehr dazu in Kapitel 18):
        y[n] = x[n] + a * y[n-1],  |a| < 1
    Fuer |a| < 1 bleibt der Ausgang bei jedem beschraenkten Eingang
    beschraenkt - BIBO-stabil (Bounded Input, Bounded Output)."""
    y = np.zeros_like(x)
    y[0] = x[0]
    for n in range(1, len(x)):
        y[n] = x[n] + a * y[n - 1]
    return y


def system_instabil(x: np.ndarray, a: float = 1.5) -> np.ndarray:
    """Dasselbe System, aber mit |a| > 1: Der Ausgang waechst mit
    jedem Schritt weiter an, selbst wenn der Eingang beschraenkt
    bleibt - BIBO-instabil."""
    y = np.zeros_like(x)
    y[0] = x[0]
    for n in range(1, len(x)):
        y[n] = x[n] + a * y[n - 1]
    return y


if __name__ == "__main__":
    sr, gitarre = testsignal_gitarre(dauer=0.02)

    # --- Linearitaet pruefen: Additivitaet und Homogenitaet ---
    rng = np.random.default_rng(1)
    a_signal = rng.normal(0, 0.3, 200)
    b_signal = rng.normal(0, 0.3, 200)
    alpha = 2.5

    for name, system in [("linear (3x)", system_linear), ("nichtlinear (x^2)", system_nichtlinear)]:
        seite_a = system(a_signal + b_signal)
        seite_b = system(a_signal) + system(b_signal)
        additivitaet_fehler = np.max(np.abs(seite_a - seite_b))

        seite_c = system(alpha * a_signal)
        seite_d = alpha * system(a_signal)
        homogenitaet_fehler = np.max(np.abs(seite_c - seite_d))

        print(f"System '{name}': Additivitaetsfehler={additivitaet_fehler:.4f}, "
              f"Homogenitaetsfehler={homogenitaet_fehler:.4f}")

    # --- Zeitinvarianz pruefen ---
    verschiebung = 10
    x_verschoben = np.concatenate([np.zeros(verschiebung), gitarre])[:len(gitarre)]

    for name, system in [("zeitinvariant", system_zeitinvariant), ("zeitvariant", system_zeitvariant)]:
        y1 = system(gitarre)
        y1_verschoben = np.concatenate([np.zeros(verschiebung), y1])[:len(gitarre)]
        y2 = system(x_verschoben)
        abweichung = np.max(np.abs(y1_verschoben - y2))
        print(f"System '{name}': Abweichung zwischen 'erst verschieben, dann System' "
              f"und 'erst System, dann verschieben' = {abweichung:.4f}")

    # --- Stabilitaet: beschraenkter Eingang, beschraenkter/unbeschraenkter Ausgang ---
    dauer_stab = 0.02
    t_stab = np.arange(int(sr * dauer_stab)) / sr
    sprung = np.ones(len(t_stab)) * 0.5  # ein beschraenkter Testeingang (Sprungfunktion)

    y_stabil = system_stabil(sprung, a=0.5)
    y_instabil = system_instabil(sprung, a=1.5)

    fig1, achsen1 = plt.subplots(1, 2, figsize=(9, 3.5))
    achsen1[0].plot(t_stab * 1000, y_stabil)
    achsen1[0].set_title("Stabil (a=0.5): Ausgang bleibt beschränkt")
    achsen1[1].plot(t_stab * 1000, y_instabil)
    achsen1[1].set_title("Instabil (a=1.5): Ausgang wächst unbegrenzt")
    for a in achsen1:
        a.set_xlabel("Zeit (ms)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel06_stabilitaet.png"), dpi=120)

    print(f"\nStabiles System: max. Ausgangswert = {np.max(np.abs(y_stabil)):.3f}")
    print(f"Instabiles System: max. Ausgangswert = {np.max(np.abs(y_instabil)):.1f} "
          f"(waechst mit laengerem Eingang unbegrenzt weiter)")

    # --- Kausal vs. nichtkausal, statisch vs. dynamisch, visuell ---
    fig2, achsen2 = plt.subplots(2, 2, figsize=(9, 6))
    t_git = np.arange(len(gitarre)) / sr * 1000

    achsen2[0, 0].plot(t_git, gitarre, label="Eingang")
    achsen2[0, 0].plot(t_git, system_statisch(gitarre), label="Ausgang (statisch, 2x)")
    achsen2[0, 0].set_title("Statisches System")
    achsen2[0, 0].legend(fontsize=7)

    achsen2[0, 1].plot(t_git, gitarre, label="Eingang")
    achsen2[0, 1].plot(t_git, system_dynamisch(gitarre), label="Ausgang (dynamisch)")
    achsen2[0, 1].set_title("Dynamisches System")
    achsen2[0, 1].legend(fontsize=7)

    achsen2[1, 0].plot(t_git, gitarre, label="Eingang")
    achsen2[1, 0].plot(t_git, system_kausal(gitarre), label="Ausgang (kausal, 1 Sample Delay)")
    achsen2[1, 0].set_title("Kausales System")
    achsen2[1, 0].legend(fontsize=7)

    achsen2[1, 1].plot(t_git, gitarre, label="Eingang")
    achsen2[1, 1].plot(t_git, system_nichtkausal(gitarre), label="Ausgang (nichtkausal, 1 Sample Vorschau)")
    achsen2[1, 1].set_title("Nichtkausales System")
    achsen2[1, 1].legend(fontsize=7)

    for zeile in achsen2:
        for a in zeile:
            a.set_xlabel("Zeit (ms)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "kapitel06_systemtypen.png"), dpi=120)

    print("\nKapitel 6 Demo abgeschlossen, Grafiken gespeichert.")
