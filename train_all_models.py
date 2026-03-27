"""
Script pour entraîner tous les modèles sur GPU avec des paramètres optimaux.
Lance les entraînements séquentiellement pour éviter les problèmes de mémoire GPU.
"""
import subprocess
import sys
from pathlib import Path
import time

def run_training(command, description):
    """Lance un entraînement et attend sa complétion."""
    print("\n" + "="*80)
    print(f"🚀 {description}")
    print("="*80)
    print(f"Commande: {' '.join(command)}")
    print()
    
    start_time = time.time()
    
    try:
        # Lancer le processus
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Afficher la sortie en temps réel
        for line in process.stdout:
            print(line, end='')
        
        # Attendre la fin
        process.wait()
        
        elapsed_time = time.time() - start_time
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        seconds = int(elapsed_time % 60)
        
        if process.returncode == 0:
            print(f"\n✅ {description} terminé avec succès!")
            print(f"⏱️  Temps d'exécution: {hours}h {minutes}min {seconds}s")
            return True
        else:
            print(f"\n❌ {description} a échoué avec le code: {process.returncode}")
            return False
            
    except Exception as e:
        print(f"\n❌ Erreur lors de l'exécution: {e}")
        return False

def main():
    python_exe = r"C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe"
    
    print("="*80)
    print("🎯 ENTRAÎNEMENT DE TOUS LES MODÈLES SUR GPU")
    print("="*80)
    print("\n📋 Plan d'entraînement:")
    print("  1. FER-2013 (30 epochs) - ~30-40 minutes")
    print("  2. CK+ (20 epochs) - ~2-3 minutes")
    print("  3. RAVDESS Audio (100 epochs) - ~5-8 minutes")
    print("\n⏱️  Durée totale estimée: ~40-50 minutes")
    print("\n" + "="*80)
    
    input("\nAppuyez sur ENTRÉE pour commencer...")
    
    # Liste des entraînements
    trainings = [
        {
            'command': [
                python_exe,
                'train_emotion_model.py',
                '--dataset', 'fer2013',
                '--epochs', '30',
                '--batch-size', '64',
                '--num-workers', '0'
            ],
            'description': 'Entraînement FER-2013 (Reconnaissance faciale)'
        },
        {
            'command': [
                python_exe,
                'train_emotion_model.py',
                '--dataset', 'ckplus',
                '--epochs', '20',
                '--batch-size', '32',
                '--num-workers', '0'
            ],
            'description': 'Entraînement CK+ (Reconnaissance faciale)'
        },
        {
            'command': [
                python_exe,
                'train_audio_model.py',
                '--epochs', '100',
                '--batch-size', '32'
            ],
            'description': 'Entraînement RAVDESS (Reconnaissance vocale)'
        }
    ]
    
    results = []
    total_start = time.time()
    
    # Exécuter tous les entraînements
    for i, training in enumerate(trainings, 1):
        print(f"\n\n{'#'*80}")
        print(f"# ÉTAPE {i}/{len(trainings)}")
        print(f"{'#'*80}")
        
        success = run_training(training['command'], training['description'])
        results.append({
            'name': training['description'],
            'success': success
        })
        
        if not success:
            print(f"\n⚠️  Avertissement: {training['description']} a échoué.")
            response = input("Voulez-vous continuer avec les entraînements suivants? (o/n): ")
            if response.lower() != 'o':
                break
    
    # Résumé final
    total_elapsed = time.time() - total_start
    hours = int(total_elapsed // 3600)
    minutes = int((total_elapsed % 3600) // 60)
    
    print("\n\n" + "="*80)
    print("📊 RÉSUMÉ DES ENTRAÎNEMENTS")
    print("="*80)
    
    for i, result in enumerate(results, 1):
        status = "✅ RÉUSSI" if result['success'] else "❌ ÉCHOUÉ"
        print(f"{i}. {result['name']}: {status}")
    
    success_count = sum(1 for r in results if r['success'])
    print(f"\n📈 Taux de réussite: {success_count}/{len(results)}")
    print(f"⏱️  Temps total: {hours}h {minutes}min")
    
    print("\n" + "="*80)
    print("🎉 ENTRAÎNEMENTS TERMINÉS!")
    print("="*80)
    print("\n💡 Prochaines étapes:")
    print("  - Exécuter: python check_model_performance.py")
    print("  - Pour vérifier les nouvelles précisions des modèles")

if __name__ == "__main__":
    main()
