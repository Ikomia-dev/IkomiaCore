// Copyright (C) 2021 Ikomia SAS
// Contact: https://www.ikomia.com
//
// This file is part of the Ikomia API libraries.
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public
// License as published by the Free Software Foundation; either
// version 3 of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with this program; if not, write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

#ifndef PYMODULEGUARD_HPP
#define PYMODULEGUARD_HPP

#include <string>
#include "boost/python.hpp"

// The Boost.Python registry is process-wide: if a copy of this extension was already loaded under another
// name (e.g. ikomia.core.pycore vs ikomia.lib.pycore), alias its content instead of re-registering every type.
template<typename MarkerType>
inline bool initAsAliasIfAlreadyLoaded()
{
    namespace bp = boost::python;
    const bp::converter::registration* reg = bp::converter::registry::query(bp::type_id<MarkerType>());
    if (reg == nullptr || reg->m_class_object == nullptr)
        return false;

    bp::object cls(bp::handle<>(bp::borrowed(reinterpret_cast<PyObject*>(reg->m_class_object))));
    bp::object moduleName = cls.attr("__module__");
    bp::dict modules = bp::extract<bp::dict>(bp::import("sys").attr("modules"));
    // A first copy that failed during init is not in sys.modules: do a full init rather than alias nothing
    if (!modules.has_key(moduleName))
        return false;

    bp::dict src = bp::extract<bp::dict>(modules[moduleName].attr("__dict__"));
    bp::object dst = bp::scope().attr("__dict__");
    bp::list keys = src.keys();
    for (bp::ssize_t i = 0; i < bp::len(keys); ++i)
    {
        std::string key = bp::extract<std::string>(keys[i]);
        if (key.rfind("__", 0) != 0)
            dst[keys[i]] = src[keys[i]];
    }
    return true;
}

#endif // PYMODULEGUARD_HPP
