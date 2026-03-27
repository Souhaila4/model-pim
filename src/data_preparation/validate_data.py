"""
Script de validation complète des données et pipelines.

Vérifie que tous les composants fonctionnent correctement:
- Nettoyage des datasets
- Chargement des données vidéo
- Chargement des données audio
- Intégrité des DataLoaders
"""
import sys
from pathlib import Path
from typing import Dict, List
import time

import torch
import numpy as np

# Ajouter le dossier parent au path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import Config, setup_logger, log_dict
from src.data_preparation.clean_datasets import DatasetCleaner
from src.data_preparation.video_dataloader import VideoDataLoaderFactory
from src.data_preparation.audio_preprocessor import AudioDataLoaderFactory


class DataValidator:
    """Validateur de données et pipelines."""
    
    def __init__(self):
        """Initialise le validateur."""
        self.logger = setup_logger("DataValidator", "validation")
        self.config = Config()
        self.results = {
            'dataset_integrity': {},
            'video_dataloaders': {},
            'audio_dataloaders': {},
            'performance': {},
            'errors': []
        }
    
    def validate_dataset_integrity(self) -> bool:
        """
        Valide l'intégrité de tous les datasets.
        
        Returns:
            True si tout est OK
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("VALIDATION DE L'INTÉGRITÉ DES DATASETS")
        self.logger.info("="*80)
        
        try:
            # Vérifier que les dossiers existent
            datasets_to_check = {
                'FER-2013': Config.VIDEO.FER2013_DIR,
                'AffectNet': Config.VIDEO.AFFECTNET_DIR,
                'CK+': Config.VIDEO.CKPLUS_DIR,
                'RAVDESS': Config.AUDIO.RAVDESS_DIR
            }
            
            for name, path in datasets_to_check.items():
                exists = path.exists()
                self.results['dataset_integrity'][name] = {
                    'exists': exists,
                    'path': str(path)
                }
                
                status = "✅" if exists else "❌"
                self.logger.info(f"{status} {name}: {path}")
                
                if not exists:
                    self.results['errors'].append(f"{name} non trouvé: {path}")
            
            # Compter les fichiers
            self.logger.info("\nComptage des fichiers...")
            
            for name, path in datasets_to_check.items():
                if path.exists():
                    if 'RAVDESS' in name:
                        file_count = len(list(path.rglob('*.wav')))
                    else:
                        file_count = len(list(path.rglob('*.png'))) + \
                                   len(list(path.rglob('*.jpg')))
                    
                    self.results['dataset_integrity'][name]['file_count'] = file_count
                    self.logger.info(f"  {name}: {file_count} fichiers")
            
            all_exist = all(r['exists'] for r in self.results['dataset_integrity'].values())
            return all_exist
        
        except Exception as e:
            self.logger.error(f"Erreur validation intégrité: {e}")
            self.results['errors'].append(str(e))
            return False
    
    def validate_video_dataloaders(self) -> bool:
        """
        Valide les DataLoaders vidéo.
        
        Returns:
            True si tout est OK
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("VALIDATION DES DATALOADERS VIDÉO")
        self.logger.info("="*80)
        
        try:
            factory = VideoDataLoaderFactory(use_gpu=False)
            
            # Tester FER-2013
            self.logger.info("\nTest FER-2013...")
            start_time = time.time()
            
            try:
                train_loader, val_loader, test_loader = factory.create_dataloaders(
                    dataset_name='fer2013',
                    batch_size=32,
                    num_workers=0,  # 0 pour éviter les problèmes Windows
                    use_augmentation=True
                )
                dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
                
                # Charger un batch
                images, labels = next(iter(dataloaders['train']))
                
                self.results['video_dataloaders']['fer2013'] = {
                    'status': 'success',
                    'train_batches': len(dataloaders['train']),
                    'val_batches': len(dataloaders['val']),
                    'test_batches': len(dataloaders['test']),
                    'image_shape': list(images.shape),
                    'labels_shape': list(labels.shape),
                    'load_time': time.time() - start_time
                }
                
                self.logger.info(f"✅ FER-2013 OK")
                self.logger.info(f"   Image shape: {images.shape}")
                self.logger.info(f"   Labels shape: {labels.shape}")
                self.logger.info(f"   Train batches: {len(dataloaders['train'])}")
                
            except Exception as e:
                self.logger.error(f"❌ Erreur FER-2013: {e}")
                self.results['video_dataloaders']['fer2013'] = {'status': 'error', 'error': str(e)}
                self.results['errors'].append(f"FER-2013 dataloader: {e}")
            
            # Tester AffectNet (optionnel si trop gros)
            self.logger.info("\nTest AffectNet (échantillon)...")
            try:
                train_loader, val_loader, test_loader = factory.create_dataloaders(
                    dataset_name='affectnet',
                    batch_size=32,
                    num_workers=0
                )
                dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
                
                images, labels = next(iter(dataloaders['train']))
                
                self.results['video_dataloaders']['affectnet'] = {
                    'status': 'success',
                    'train_batches': len(dataloaders['train']),
                    'image_shape': list(images.shape)
                }
                
                self.logger.info(f"✅ AffectNet OK")
                
            except Exception as e:
                self.logger.warning(f"⚠️  AffectNet: {e}")
                self.results['video_dataloaders']['affectnet'] = {'status': 'warning', 'error': str(e)}
            
            return True
        
        except Exception as e:
            self.logger.error(f"Erreur validation vidéo: {e}")
            self.results['errors'].append(str(e))
            return False
    
    def validate_audio_dataloaders(self) -> bool:
        """
        Valide les DataLoaders audio.
        
        Returns:
            True si tout est OK
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("VALIDATION DES DATALOADERS AUDIO")
        self.logger.info("="*80)
        
        try:
            factory = AudioDataLoaderFactory()
            
            self.logger.info("\nTest RAVDESS...")
            start_time = time.time()
            
            try:
                # Tester MFCC
                train_loader, val_loader, test_loader = factory.create_dataloaders(
                    batch_size=16,
                    num_workers=0,
                    feature_type='mfcc',
                    precompute_features=False  # Pour test rapide
                )
                dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
                
                # Charger un batch
                features, labels = next(iter(dataloaders['train']))
                
                self.results['audio_dataloaders']['ravdess_mfcc'] = {
                    'status': 'success',
                    'train_batches': len(dataloaders['train']),
                    'val_batches': len(dataloaders['val']),
                    'test_batches': len(dataloaders['test']),
                    'features_shape': list(features.shape),
                    'labels_shape': list(labels.shape),
                    'load_time': time.time() - start_time
                }
                
                self.logger.info(f"✅ RAVDESS (MFCC) OK")
                self.logger.info(f"   Features shape: {features.shape}")
                self.logger.info(f"   Labels shape: {labels.shape}")
                self.logger.info(f"   Train batches: {len(dataloaders['train'])}")
                
            except Exception as e:
                self.logger.error(f"❌ Erreur RAVDESS: {e}")
                self.results['audio_dataloaders']['ravdess_mfcc'] = {'status': 'error', 'error': str(e)}
                self.results['errors'].append(f"RAVDESS dataloader: {e}")
            
            return True
        
        except Exception as e:
            self.logger.error(f"Erreur validation audio: {e}")
            self.results['errors'].append(str(e))
            return False
    
    def test_performance(self) -> bool:
        """
        Test de performance des DataLoaders.
        
        Returns:
            True si tout est OK
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("TEST DE PERFORMANCE")
        self.logger.info("="*80)
        
        try:
            # Test vidéo
            self.logger.info("\nTest vitesse chargement vidéo...")
            factory = VideoDataLoaderFactory(use_gpu=False)
            
            train_loader, val_loader, test_loader = factory.create_dataloaders(
                dataset_name='fer2013',
                batch_size=64,
                num_workers=0
            )
            dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
            
            # Mesurer le temps pour 10 batchs
            start_time = time.time()
            for i, (images, labels) in enumerate(dataloaders['train']):
                if i >= 10:
                    break
            
            video_time = time.time() - start_time
            video_throughput = (10 * 64) / video_time  # images/sec
            
            self.results['performance']['video'] = {
                'time_10_batches': video_time,
                'throughput_images_per_sec': video_throughput
            }
            
            self.logger.info(f"  Temps pour 10 batchs: {video_time:.2f}s")
            self.logger.info(f"  Débit: {video_throughput:.1f} images/sec")
            
            # Test audio
            self.logger.info("\nTest vitesse chargement audio...")
            audio_factory = AudioDataLoaderFactory()
            
            train_loader, val_loader, test_loader = audio_factory.create_dataloaders(
                batch_size=32,
                num_workers=0,
                precompute_features=False
            )
            audio_dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
            
            start_time = time.time()
            for i, (features, labels) in enumerate(audio_dataloaders['train']):
                if i >= 10:
                    break
            
            audio_time = time.time() - start_time
            audio_throughput = (10 * 32) / audio_time  # samples/sec
            
            self.results['performance']['audio'] = {
                'time_10_batches': audio_time,
                'throughput_samples_per_sec': audio_throughput
            }
            
            self.logger.info(f"  Temps pour 10 batchs: {audio_time:.2f}s")
            self.logger.info(f"  Débit: {audio_throughput:.1f} samples/sec")
            
            return True
        
        except Exception as e:
            self.logger.error(f"Erreur test performance: {e}")
            self.results['errors'].append(str(e))
            return False
    
    def run_full_validation(self) -> Dict:
        """
        Lance une validation complète.
        
        Returns:
            Dictionnaire de résultats
        """
        self.logger.info("="*80)
        self.logger.info("VALIDATION COMPLÈTE DES DONNÉES")
        self.logger.info("="*80)
        
        start_time = time.time()
        
        # 1. Intégrité des datasets
        integrity_ok = self.validate_dataset_integrity()
        
        # 2. DataLoaders vidéo
        video_ok = self.validate_video_dataloaders() if integrity_ok else False
        
        # 3. DataLoaders audio
        audio_ok = self.validate_audio_dataloaders() if integrity_ok else False
        
        # 4. Performance
        perf_ok = self.test_performance() if (video_ok and audio_ok) else False
        
        # Résumé
        total_time = time.time() - start_time
        
        self.logger.info("\n" + "="*80)
        self.logger.info("RÉSUMÉ DE LA VALIDATION")
        self.logger.info("="*80)
        
        summary = {
            'Intégrité datasets': "✅ OK" if integrity_ok else "❌ ÉCHEC",
            'DataLoaders vidéo': "✅ OK" if video_ok else "❌ ÉCHEC",
            'DataLoaders audio': "✅ OK" if audio_ok else "❌ ÉCHEC",
            'Tests performance': "✅ OK" if perf_ok else "❌ ÉCHEC",
            'Temps total': f"{total_time:.1f}s",
            'Erreurs': len(self.results['errors'])
        }
        
        log_dict(self.logger, summary, title="RÉSULTATS")
        
        if self.results['errors']:
            self.logger.warning("\n⚠️  Erreurs détectées:")
            for error in self.results['errors']:
                self.logger.warning(f"  - {error}")
        else:
            self.logger.info("\n✅ Validation complète réussie!")
        
        # Ajouter le résumé aux résultats
        self.results['summary'] = summary
        self.results['total_time'] = total_time
        
        return self.results
    
    def quick_validation(self) -> bool:
        """
        Validation rapide (juste vérifier que tout charge).
        
        Returns:
            True si OK
        """
        self.logger.info("Validation rapide...")
        
        try:
            # Vérifier datasets
            fer_exists = Config.VIDEO.FER2013_DIR.exists()
            ravdess_exists = Config.AUDIO.RAVDESS_DIR.exists()
            
            if not fer_exists or not ravdess_exists:
                self.logger.error("Datasets manquants")
                return False
            
            # Tester un petit batch vidéo
            video_factory = VideoDataLoaderFactory(use_gpu=False)
            train_v, val_v, test_v = video_factory.create_dataloaders(
                dataset_name='fer2013',
                batch_size=8,
                num_workers=0
            )
            video_loaders = {'train': train_v, 'val': val_v, 'test': test_v}
            images, labels = next(iter(video_loaders['train']))
            
            # Tester un petit batch audio
            audio_factory = AudioDataLoaderFactory()
            train_a, val_a, test_a = audio_factory.create_dataloaders(
                batch_size=8,
                num_workers=0,
                precompute_features=False
            )
            audio_loaders = {'train': train_a, 'val': val_a, 'test': test_a}
            features, labels = next(iter(audio_loaders['train']))
            
            self.logger.info("✅ Validation rapide OK!")
            return True
        
        except Exception as e:
            self.logger.error(f"❌ Validation rapide échouée: {e}")
            return False


def main():
    """Fonction principale."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Valider les données et pipelines")
    parser.add_argument(
        '--quick',
        action='store_true',
        help="Validation rapide uniquement"
    )
    parser.add_argument(
        '--integrity-only',
        action='store_true',
        help="Vérifier uniquement l'intégrité des datasets"
    )
    
    args = parser.parse_args()
    
    validator = DataValidator()
    
    if args.quick:
        success = validator.quick_validation()
        return 0 if success else 1
    elif args.integrity_only:
        success = validator.validate_dataset_integrity()
        return 0 if success else 1
    else:
        results = validator.run_full_validation()
        return 0 if len(results['errors']) == 0 else 1


if __name__ == "__main__":
    exit(main())
