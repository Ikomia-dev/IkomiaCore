add_library(ikUtils SHARED
    CException.cpp
    CException.h
    CLogManager.cpp
    CLogManager.h
    CMemoryInfo.cpp
    CMemoryInfo.h
    CNetworkManager.cpp
    CNetworkManager.h
    CProgressSignalHandler.cpp
    CProgressSignalHandler.h
    CTimer.hpp
    CTreeDbManager.hpp
    CWindowsDeviceEnumerator.cpp
    CWindowsDeviceEnumerator.h
    Containers/CQueue.hpp
    DesignPattern/CAbstractFactory.hpp
    DesignPattern/CFactoryRegister.hpp
    DesignPattern/CObjectLocker.hpp
    DesignPattern/CSingleton.hpp
    ExceptionCode.hpp
    PythonThread.hpp
    PyModuleGuard.hpp
    UnitTestUtils.hpp
    UtilsDefine.hpp
    UtilsGlobal.hpp
    UtilsTools.hpp
    Widgets/CBrowseFileWidget.cpp
    Widgets/CBrowseFileWidget.h
    Widgets/CColorPushButton.cpp
    Widgets/CColorPushButton.h
    Widgets/FancyTabBar/fancytab.cpp
    Widgets/FancyTabBar/fancytab.h
    Widgets/FancyTabBar/fancytabbar.cpp
    Widgets/FancyTabBar/fancytabbar.h
    Widgets/FancyTabBar/stylehelper.cpp
    Widgets/FancyTabBar/stylehelper.h
    Widgets/QtPropertyBrowser/qtbuttonpropertybrowser.cpp
    Widgets/QtPropertyBrowser/qtbuttonpropertybrowser.h
    Widgets/QtPropertyBrowser/qteditorfactory.cpp
    Widgets/QtPropertyBrowser/qteditorfactory.h
    Widgets/QtPropertyBrowser/qtgroupboxpropertybrowser.cpp
    Widgets/QtPropertyBrowser/qtgroupboxpropertybrowser.h
    Widgets/QtPropertyBrowser/qtpropertybrowser.cpp
    Widgets/QtPropertyBrowser/qtpropertybrowser.h
    Widgets/QtPropertyBrowser/qtpropertybrowserutils.cpp
    Widgets/QtPropertyBrowser/qtpropertybrowserutils_p.h
    Widgets/QtPropertyBrowser/qtpropertymanager.cpp
    Widgets/QtPropertyBrowser/qtpropertymanager.h
    Widgets/QtPropertyBrowser/qttreepropertybrowser.cpp
    Widgets/QtPropertyBrowser/qttreepropertybrowser.h
    Widgets/QtPropertyBrowser/qtvariantproperty.cpp
    Widgets/QtPropertyBrowser/qtvariantproperty.h
    base64.hpp
    qaesencryption.cpp
    qaesencryption.h
    CSemanticVersion.h
    CSemanticVersion.cpp
    pch.hpp
    CExtensibleEnum.hpp
)

set_target_properties(ikUtils PROPERTIES VERSION ${IKOMIA_VERSION} SOVERSION ${IKOMIA_VERSION})

set(PUBLIC_HEADERS_UTILS
    CException.h
    CLogManager.h
    UtilsTools.hpp
    ExceptionCode.hpp
    CMemoryInfo.h
    CTimer.hpp
    UtilsGlobal.hpp
    UtilsDefine.hpp
    CProgressSignalHandler.h
    CWindowsDeviceEnumerator.h
    PythonThread.hpp
    PyModuleGuard.hpp
    CSemanticVersion.h
)

set(PUBLIC_HEADERS_DESIGN_PATTERN
    DesignPattern/CFactoryRegister.hpp
    DesignPattern/CAbstractFactory.hpp
    DesignPattern/CSingleton.hpp
    DesignPattern/CObjectLocker.hpp
)

set(PUBLIC_HEADERS_CONTAINERS
    Containers/CQueue.hpp
)

set(PUBLIC_HEADERS_WIDGETS
    Widgets/CColorPushButton.h
    Widgets/CBrowseFileWidget.h
)

target_precompile_headers(ikUtils PRIVATE
    pch.hpp
)

target_include_directories(ikUtils PRIVATE
    Widgets/FancyTabBar
    Widgets/QtPropertyBrowser
)

target_compile_definitions(ikUtils PRIVATE
    QT_QTPROPERTYBROWSER_EXPORT
    UTILS_LIBRARY
)

target_compile_features(ikUtils PRIVATE cxx_std_17)

target_link_libraries(ikUtils PRIVATE
    Qt::Core
    Qt::Gui
    Qt::Network
    Qt::Sql
    Qt::Widgets
    OpenMP::OpenMP_CXX
    Python3::Python
    ${BOOST_PYTHON_TARGET}
    opencv_core
)

# Translations
qt6_create_translation(QM_FILE ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_LIST_DIR}/Translations/utils_fr.ts)

set(QTPROP_RESOURCES "")
qt6_add_resources(QTPROP_RESOURCES Widgets/QtPropertyBrowser/qtpropertybrowser.qrc)
target_sources(ikUtils PRIVATE ${QTPROP_RESOURCES})

install(TARGETS ikUtils
    LIBRARY DESTINATION ${CMAKE_INSTALL_IKOMIA_LIB}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_IKOMIA_LIB}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_IKOMIA_LIB}
    RUNTIME DESTINATION ${CMAKE_INSTALL_IKOMIA_LIB}
)

install(FILES ${PUBLIC_HEADERS_UTILS}
    DESTINATION ${CMAKE_INSTALL_IKOMIA_INCLUDE}/Utils
)

install(FILES ${PUBLIC_HEADERS_DESIGN_PATTERN}
    DESTINATION ${CMAKE_INSTALL_IKOMIA_INCLUDE}/Utils/DesignPattern
)

install(FILES ${PUBLIC_HEADERS_CONTAINERS}
    DESTINATION ${CMAKE_INSTALL_IKOMIA_INCLUDE}/Utils/Containers
)

install(FILES ${PUBLIC_HEADERS_WIDGETS}
    DESTINATION ${CMAKE_INSTALL_IKOMIA_INCLUDE}/Utils/Widgets
)
