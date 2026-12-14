import joblib
import numpy as np
import pandas as pd
import sys

def get_float_input(prompt, min_val, max_val):
    while True:
        try:
            val = float(input(prompt))
            if min_val <= val <= max_val:
                return val
            else:
                print(f"Введіть значення у діапазоні від {min_val} до {max_val}.")
        except ValueError:
            print(" Введіть коректне число.")

def main():
    print("Система підтримки прийняття рішень, діагностика ССЗ")

    # Завантаження навченої моделі та скейлера
    try:
        artifact = joblib.load('heart_disease_model.pkl')
        model = artifact['model']
        scaler = artifact['scaler']
        model_name = artifact['model_name']
        feature_names = artifact['feature_names']
        print(f"Модель: {model_name}\n")
    except FileNotFoundError:
        print("heart_disease_model.pkl не знайдено!")
        print("Спершу виконайте скрипн навчання")
        sys.exit(1)

    while True:
        print("Оберіть режим роботи:")
        print("  1 — Ввести клінічні показники пацієнта вручну")
        print("  2 — Протестувати на контрольному прикладі (пацієнт з високим ризиком)")
        print("  3 — Протестувати на контрольному прикладі (здоровий пацієнт)")
        print("  0 — Вихід")

        choice = input("\nВи обрали: ").strip()

        if choice == '0':
            print("Завершення роботи програми")
            break
        elif choice == '2':
            patient_data = [62, 1, 4, 160, 286, 0, 2, 108, 1, 1.5, 2, 3, 3]
            print("\nЗавантажено профіль пацієнта (62 роки, чоловік, асимптоматичний біль, тиск 160 ...)")
        elif choice == '3':
            patient_data = [41, 0, 2, 130, 204, 0, 2, 172, 0, 1.4, 1, 0, 3]
            print("\nЗавантажено профіль пацієнта (41 рік, жінка, тиск 130, пульс 172 ...)")
        elif choice == '1':
            print("\nВведіть клінічні показники пацієнта")
            age = get_float_input("1. Вік пацієнта (20-100): ", 20, 100)
            sex = get_float_input("2. Стать (0 - Жіноча, 1 - Чоловіча): ", 0, 1)
            cp = get_float_input("3. Тип болю в грудях (1 - типова стенокардія, 2 - атипова, 3 - неангінальний, 4 - асимптоматичний): ", 1, 4)
            trestbps = get_float_input("4. Артеріальний тиск у спокої (мм рт. ст., 80-250): ", 80, 250)
            chol = get_float_input("5. Рівень холестерину в сироватці (мг/дл, 100-600): ", 100, 600)
            fbs = get_float_input("6. Цукор крові натщесерце більше 120 мг/дл? (0 - Ні, 1 - Так): ", 0, 1)
            restecg = get_float_input("7. Результати ЕКГ у спокої (0 - норма, 1 - аномалія ST-T, 2 - гіпертрофія ЛШ): ", 0, 2)
            thalach = get_float_input("8. Максимальна досягнута частота серцевих скорочень (уд/хв, 60-220): ", 60, 220)
            exang = get_float_input("9. Стенокардія, індукована фізичним навантаженням (0 - Ні, 1 - Так): ", 0, 1)
            oldpeak = get_float_input("10. Депресія сегмента ST внаслідок навантаження (0.0 - 7.0): ", 0.0, 7.0)
            slope = get_float_input("11. Нахил пікового сегмента ST (1 - висхідний, 2 - плоский, 3 - низхідний): ", 1, 3)
            ca = get_float_input("12. Кількість великих судин (0-3), забарвлених при флюороскопії: ", 0, 3)
            thal = get_float_input("13. Таласемія / сцинтиграфія (3 - норма, 6 - фіксований дефект, 7 - оборотний дефект): ", 3, 7)

            patient_data = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
        else:
            print("Невірний вибір. Спробуйте ще раз.\n")
            continue

        # Перетворення у DataFrame
        input_df = pd.DataFrame([patient_data], columns=feature_names)

        # Масштабування вхідних даних
        input_scaled = scaler.transform(input_df)

        # Прогнозування
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1] * 100

        print("Результат клінічного прогнозування:")
        print(f"Розрахункова ймовірність наявності патології: {probability:.1f}%")

        if prediction == 1:
            print("ВИСНОВОК: Ризик ССЗ: ВИСОКИЙ")
            print("Рекомендація: Необхідне поглиблене кардіологічне обстеження.")
        else:
            print("ВИСНОВОК: Ризик ССЗ: НИЗЬКИЙ ")
            print("Рекомендація: Плановий профілактичний огляд та контроль факторів ризику.")

if __name__ == "__main__":
    main()