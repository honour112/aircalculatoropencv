AIR CALCULATOR - POO TP L2IN - NKWAMBI HONOUR KEBLE

VERSION PORTABLE (Windows 10/11 64 bits)
1. Extraire le fichier ZIP final dans un dossier.
2. Ouvrir AirCalculator.exe. Garder les DLL dans le meme dossier.
3. Autoriser la webcam dans les parametres Windows si necessaire.
4. Lever l'index devant un fond uni. Maintenir le curseur sur une touche 0,85 seconde.
5. Eloigner le doigt pour selectionner de nouveau la meme touche.
6. Souris et clavier disponibles si la reconnaissance echoue. Q ou Esc pour quitter.

La reconnaissance utilise la segmentation HSV, les contours, l'enveloppe convexe et une heuristique de detection du doigt. Elle depend de l'eclairage et du fond; ce n'est pas un modele de suivi de mains entraine. Tester la webcam avant la presentation. L'historique affiche la derniere expression.

COMPILATION (uniquement sur GitHub Actions)
Le workflow .github/workflows/windows.yml utilise le SDK OpenCV 4.11.0 officiel, MSVC et CMake sur un serveur Windows. Il produit un artifact AirCalculator-Portable-Windows-x64. Le professeur n'a rien a compiler.
