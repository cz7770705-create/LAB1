import pandas as pd
import numpy as np
import os
import re
import glob

def clean_tech_features(df, cols):
    for col in cols:
        if col not in df.columns:
            continue
        def extract_num(x):
            if pd.isna(x):
                return np.nan
            match = re.match(r'^\s*-?\d+\.?\d*', str(x))
            if match:
                return float(match.group())
            return np.nan
        df[col] = df[col].apply(extract_num)
    return df

def find_data_file(search_dirs, patterns):
    for directory in search_dirs:
        for pattern in patterns:
            full_pattern = os.path.join(directory, pattern)
            files = glob.glob(full_pattern)
            if files:
                return files[0]
    return None

def main():
    # 输出目录
    os.makedirs('data', exist_ok=True)

    # 搜索根目录和 data/ 子目录
    search_dirs = ['.', 'data']

    # 每个文件的可能模式（支持多种扩展名）
    patterns1 = ['car_data.csv', 'car_data (1).csv', 'car_data.xls', 'car_data.xlsx', 'car_data*.csv', 'car_data*.*']
    patterns2 = ['Car_details_v3.csv', 'Car_details_v3 (1).csv', 'Car_details_v3.xls', 'Car_details_v3.xlsx', 'Car_details_v3*.*']
    patterns3 = ['CAR_DETAILS_FROM_CAR_DEKHO.csv', 'CAR_DETAILS_FROM_CAR_DEKHO (1).csv', 
                 'CAR_DETAILS_FROM_CAR_DEKHO.xls', 'CAR_DETAILS_FROM_CAR_DEKHO.xlsx', 'CAR_DETAILS*.*']

    file1 = find_data_file(search_dirs, patterns1)
    file2 = find_data_file(search_dirs, patterns2)
    file3 = find_data_file(search_dirs, patterns3)

    print("搜索到的文件：")
    print("car_data:", file1)
    print("Car_details_v3:", file2)
    print("CAR_DETAILS:", file3)

    if not file1 or not file2 or not file3:
        raise FileNotFoundError("无法找到三个原始数据文件，请确认它们位于项目根目录或 data/ 子目录下。")

    # 读取文件（支持 csv 和 excel）
    def read_any(filepath):
        try:
            return pd.read_csv(filepath)
        except:
            return pd.read_excel(filepath)

    df1 = read_any(file1)
    df2 = read_any(file2)
    df3 = read_any(file3)

    # 统一列名（根据实际列名调整）
    df1 = df1.rename(columns={
        'Car_Name': 'name', 'Year': 'year', 'Selling_Price': 'selling_price',
        'Present_Price': 'present_price', 'Kms_Driven': 'km_driven',
        'Fuel_Type': 'fuel', 'Seller_Type': 'seller_type',
        'Transmission': 'transmission', 'Owner': 'owner'
    })
    df2 = df2.rename(columns={
        'name': 'name', 'year': 'year', 'selling_price': 'selling_price',
        'km_driven': 'km_driven', 'fuel': 'fuel', 'seller_type': 'seller_type',
        'transmission': 'transmission', 'owner': 'owner'
    })
    df3 = df3.rename(columns={
        'name': 'name', 'year': 'year', 'selling_price': 'selling_price',
        'km_driven': 'km_driven', 'fuel': 'fuel', 'seller_type': 'seller_type',
        'transmission': 'transmission', 'owner': 'owner'
    })

    # 合并
    df = pd.concat([df1, df2, df3], ignore_index=True, sort=False)

    # 清洗
    df = df.drop_duplicates()
    df = df[df['selling_price'] > 0]
    df = df[df['km_driven'] >= 0]

    # 去除极端值
    q99 = df['selling_price'].quantile(0.99)
    df = df[df['selling_price'] <= q99]
    q995 = df['km_driven'].quantile(0.995)
    df = df[df['km_driven'] <= q995]

    # 车龄
    current_year = df['year'].max()
    df['car_age'] = current_year - df['year']

    # 清洗技术特征
    tech_cols = ['engine', 'max_power', 'torque', 'mileage']
    df = clean_tech_features(df, tech_cols)
    df = df.dropna()

    # 保存
    output_path = 'data/cleaned.csv'
    df.to_csv(output_path, index=False)
    print(f"\n清洗完成！样本数: {len(df)}")
    print(f"输出文件: {output_path}")

if __name__ == '__main__':
    main()