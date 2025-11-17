import numpy as np
from grid import MondeGrille

def evaluation_politique(politique, env, seuil=1e-4):
    valeurs = np.zeros(env.n * env.n)

    while True:
        variation_max = 0
        nouvelles_valeurs = valeurs.copy()

        for etat in env.etats:
            if etat in env.etats_terminaux:
                continue

            action = politique[etat]
            prochain_etat, recompense = env.etape(etat, action)
            nouvelles_valeurs[etat] = recompense + env.gamma * valeurs[prochain_etat]

            variation_max = max(variation_max, abs(nouvelles_valeurs[etat] - valeurs[etat]))

        valeurs = nouvelles_valeurs
        if variation_max < seuil:
            break

    return valeurs


def iteration_politique(n=4, gamma=1.0):
    env = MondeGrille(n, gamma)

    politique = np.zeros(n*n, dtype=int)  

    while True:
        valeurs = evaluation_politique(politique, env)
        politique_stable = True

        for etat in env.etats:
            if etat in env.etats_terminaux:
                continue

            ancienne_action = politique[etat]

            valeurs_actions = []
            for action in env.actions:
                prochain_etat, recompense = env.etape(etat, action)
                valeurs_actions.append(recompense + gamma * valeurs[prochain_etat])

            politique[etat] = np.argmax(valeurs_actions)

            if ancienne_action != politique[etat]:
                politique_stable = False

        if politique_stable:
            break

    return valeurs, politique


if __name__ == "__main__":
    for gamma in [0.9, 0.8]:
        valeurs, politique = iteration_politique(gamma=gamma)
        print("Gamma =", gamma)
        print("Fonction de valeur :\n", valeurs.reshape(4, 4))
        print("Politique :\n", politique.reshape(4, 4))
