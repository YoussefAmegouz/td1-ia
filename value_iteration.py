import numpy as np
from grid import MondeGrille

def iteration_valeurs(n=4, gamma=1.0, seuil=1e-4):
    env = MondeGrille(n, gamma)
    valeurs = np.zeros(n*n)

    while True:
        variation_max = 0
        nouvelles_valeurs = valeurs.copy()

        for etat in env.etats:
            if etat in env.etats_terminaux:
                continue

            liste_valeurs = []
            for action in env.actions:
                prochain_etat, recompense = env.etape(etat, action)
                liste_valeurs.append(recompense + gamma * valeurs[prochain_etat])

            nouvelles_valeurs[etat] = max(liste_valeurs)
            variation_max = max(variation_max, abs(nouvelles_valeurs[etat] - valeurs[etat]))

        valeurs = nouvelles_valeurs
        if variation_max < seuil:
            break

    politique = np.zeros(n*n, dtype=int)

    for etat in env.etats:
        if etat in env.etats_terminaux:
            politique[etat] = -1
            continue

        liste_valeurs = []
        for action in env.actions:
            prochain_etat, recompense = env.etape(etat, action)
            liste_valeurs.append(recompense + gamma * valeurs[prochain_etat])

        politique[etat] = np.argmax(liste_valeurs)

    return valeurs, politique


if __name__ == "__main__":
    for gamma in [1.0, 0.9, 0.8]:
        valeurs, politique = iteration_valeurs(gamma=gamma)
        print("Gamma =", gamma)
        print("Fonction de valeur :\n", valeurs.reshape(4,4))
        print("Politique :\n", politique.reshape(4,4))
