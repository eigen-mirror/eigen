// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

constexpr double pi = static_cast<double>(EIGEN_PI);
Array3d v(pi, pi / 2, pi / 3);
cout << v.sin() << endl;
