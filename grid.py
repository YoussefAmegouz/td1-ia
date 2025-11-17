import numpy as np

class MondeGrille:
    def __init__(self, n=4, gamma=1.0):
        self.n = n
        self.gamma = gamma

        self.etats = list(range(n * n))
        self.etats_terminaux = [0, n * n - 1]  

        self.actions = [0, 1, 2, 3]

    def etape(self, etat, action):
        """
        Retourne : (prochain_etat, récompense)
        """
        
        if etat in self.etats_terminaux:
            return etat, 0

        ligne, colonne = divmod(etat, self.n)

        if action == 0:        
            ligne_suiv, col_suiv = max(ligne - 1, 0), colonne
        elif action == 1:   
            ligne_suiv, col_suiv = ligne, min(colonne + 1, self.n - 1)
        elif action == 2:     
            ligne_suiv, col_suiv = min(ligne + 1, self.n - 1), colonne
        else:                  
            ligne_suiv, col_suiv = ligne, max(colonne - 1, 0)

        prochain_etat = ligne_suiv * self.n + col_suiv

        if prochain_etat == etat:
            return etat, -1

        return prochain_etat, -1
