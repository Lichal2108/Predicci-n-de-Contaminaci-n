# Demo de Resultados - Sistema de Machine Learning
# Muestra los resultados en consola para verificación

from etapa4_interfaz_grafica import mostrar_resultados

def main():
    print("="*70)
    print("DEMO - SISTEMA DE MACHINE LEARNING")
    print("="*70)
    
    # Obtener resultados
    resultados = mostrar_resultados()
    
    if resultados:
        print("\n" + "="*70)
        print("RESULTADOS FINALES - COMPARACIÓN DE MODELOS")
        print("="*70)
        
        # Crear tabla de resultados
        print(f"\n{'Modelo':<20} {'MAE':<10} {'RMSE':<10} {'R²':<10} {'Tiempo(s)':<10}")
        print("-" * 70)
        
        for modelo, metricas in resultados.items():
            print(f"{modelo:<20} {metricas['mae']:<10.4f} {metricas['rmse']:<10.4f} "
                  f"{metricas['r2']:<10.4f} {metricas['time']:<10.2f}")
        
        # Encontrar el mejor modelo
        mejor_modelo = min(resultados.items(), key=lambda x: x[1]['rmse'])
        print(f"\n[GANADOR] MEJOR MODELO: {mejor_modelo[0]}")
        print(f"   RMSE: {mejor_modelo[1]['rmse']:.4f}")
        print(f"   R²: {mejor_modelo[1]['r2']:.4f}")
        print(f"   Tiempo: {mejor_modelo[1]['time']:.2f} segundos")
        
        print(f"\n[OK] Sistema funcionando correctamente!")
        print(f"[INFO] {len(resultados)} modelos evaluados exitosamente")
        
    else:
        print("[ERROR] No se pudieron obtener los resultados")

if __name__ == "__main__":
    main()
